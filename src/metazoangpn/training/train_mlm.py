"""Train the symmetric Axial MSA Transformer with DDP."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, DistributedSampler, Subset

from metazoangpn.models.axial import AxialMSA, DEFAULT_DIST_SCALE, GAP, VOCAB
from metazoangpn.training.mask import make_masks


class WindowDataset(Dataset):
    """Windows plus a per-window domain tag (0 = CNE, 1 = exon).

    The tag drives the domain-balanced loss; stores without a ``category``
    column fall back to ``default_domain`` (the exon-only phase uses 1).
    """

    def __init__(self, store: Path, split: str, default_domain: int = 1) -> None:
        self.windows = np.load(str(store / f"{split}.npy"), mmap_mode="r")
        import pandas as pd

        self.meta = pd.read_parquet(store / f"{split}_meta.parquet")
        if "category" in self.meta.columns:
            self.domain = self.meta["category"].map({"cne": 0, "exon": 1}).fillna(default_domain).to_numpy("int64")
        else:
            self.domain = np.full(len(self.meta), default_domain, dtype="int64")

    def __len__(self) -> int:
        return self.windows.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        tokens = np.asarray(self.windows[index]).astype(np.int64)  # (L, N)
        return {"tokens": torch.from_numpy(tokens),
                "domain": torch.tensor(int(self.domain[index]), dtype=torch.long)}


# ---------------------------------------------------------------- masking


def sample_species_indices(
    n_species: int,
    max_species: int,
    clades: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    pairwise_cpu: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample ``max_species`` distinct species indices.

    When ``clades`` is provided, balances one representative per clade first.
    Otherwise, when ``pairwise_cpu`` is provided, uses randomized farthest-point
    sampling (probability proportional to squared distance to the chosen set)
    so phylogenetic diversity is covered automatically without external clade
    labels.  Falls back to uniform sampling if neither is given.

    Returns a sorted 1-D ``long`` tensor on CPU so callers can slice
    ``tokens[:, :, idx]``, ``pairwise[idx][:, idx]`` and ``clades[:, idx]``.
    """
    if max_species <= 0 or max_species >= n_species:
        return torch.arange(n_species, dtype=torch.long)

    chosen: list[int] = []
    used = torch.zeros(n_species, dtype=torch.bool)
    if clades is not None:
        clade_order = torch.randperm(clades.shape[0], generator=generator).tolist()
        for c_idx in clade_order:
            if len(chosen) >= max_species:
                break
            members = torch.nonzero(clades[c_idx], as_tuple=False).flatten()
            members = members[~used[members]]
            if members.numel() == 0:
                continue
            pick = int(members[torch.randint(0, members.numel(), (1,), generator=generator).item()].item())
            chosen.append(pick)
            used[pick] = True
    elif pairwise_cpu is not None:
        first = int(torch.randint(0, n_species, (1,), generator=generator).item())
        chosen.append(first)
        used[first] = True
        min_d = pairwise_cpu[:, first].clone().clamp(min=0.0)
        min_d[used] = 0.0
        while len(chosen) < max_species:
            weights = min_d.pow(2)
            total = float(weights.sum().item())
            if total <= 1e-12:
                pool = torch.nonzero(~used, as_tuple=False).flatten()
                pick = int(pool[torch.randint(0, pool.numel(), (1,), generator=generator).item()].item())
            else:
                pick = int(torch.multinomial(weights / total, 1, generator=generator).item())
            chosen.append(pick)
            used[pick] = True
            min_d = torch.minimum(min_d, pairwise_cpu[:, pick].clamp(min=0.0))
            min_d[used] = 0.0

    remaining = max_species - len(chosen)
    if remaining > 0:
        pool = torch.nonzero(~used, as_tuple=False).flatten()
        perm = torch.randperm(pool.numel(), generator=generator)[:remaining]
        chosen.extend(pool[perm].tolist())

    return torch.tensor(sorted(chosen), dtype=torch.long)


def compute_domain_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weight: torch.Tensor,
    domain: torch.Tensor | None,
    balanced_loss: bool,
) -> tuple[torch.Tensor, float, float]:
    """Weighted MLM cross-entropy, optionally balanced 0.5/0.5 across CNE and exon."""
    loss_unreduced = F.cross_entropy(
        logits.float().reshape(-1, VOCAB), labels.reshape(-1),
        reduction="none", ignore_index=-100,
    ).reshape_as(labels)
    l_cne = l_exon = float("nan")
    if balanced_loss and domain is not None:
        is_exon = (domain == 1)[:, None, None].expand_as(weight)

        def domain_mean(mask: torch.Tensor):
            w = weight * mask
            denom = w.sum()
            if float(denom) < 1.0:
                return None
            return (loss_unreduced * w).sum() / denom

        t_cne = domain_mean(~is_exon)
        t_exon = domain_mean(is_exon)
        if t_cne is None and t_exon is None:
            loss = (loss_unreduced * weight).sum() / weight.sum().clamp(min=1.0)
        elif t_cne is None:
            loss = t_exon
        elif t_exon is None:
            loss = t_cne
        else:
            loss = 0.5 * t_cne + 0.5 * t_exon
        l_cne = float(t_cne) if t_cne is not None else float("nan")
        l_exon = float(t_exon) if t_exon is not None else float("nan")
    else:
        denom = weight.sum().clamp(min=1.0)
        loss = (loss_unreduced * weight).sum() / denom
    return loss, l_cne, l_exon


def make_val_indices(domain: np.ndarray, max_samples: int, seed: int = 0) -> list[int]:
    """Deterministic stratified validation indices (balances CNE and exon).

    Mixed stores created by ``make_mixed_store.py`` are concatenated (all CNE
    then all exon), so taking the first ``N`` rows would silently drop exon.
    """
    rng = np.random.default_rng(seed)
    cne_idx = np.nonzero(domain == 0)[0]
    exon_idx = np.nonzero(domain == 1)[0]
    if len(cne_idx) > 0 and len(exon_idx) > 0:
        half = max(1, max_samples // 2)
        pick_c = rng.choice(cne_idx, size=min(half, len(cne_idx)), replace=False)
        pick_e = rng.choice(exon_idx, size=min(max_samples - len(pick_c), len(exon_idx)), replace=False)
        if len(pick_c) + len(pick_e) < max_samples and len(cne_idx) > len(pick_c):
            rest = np.setdiff1d(cne_idx, pick_c, assume_unique=True)
            extra = rng.choice(rest, size=min(max_samples - len(pick_c) - len(pick_e), len(rest)), replace=False)
            pick_c = np.concatenate([pick_c, extra])
        chosen = np.concatenate([pick_c, pick_e])
        rng.shuffle(chosen)
        return chosen.tolist()
    all_idx = np.arange(len(domain))
    chosen = rng.choice(all_idx, size=min(max_samples, len(all_idx)), replace=False)
    return chosen.tolist()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    pairwise: torch.Tensor,
    dist_scale: float,
    device: torch.device,
    args: argparse.Namespace,
    neighbors: torch.Tensor | None,
    clades: torch.Tensor | None,
) -> tuple[float, float, float]:
    """Deterministic validation loss on full species set (rank 0 helper)."""
    was_training = model.training
    model.eval()
    rng_devices = [device] if device.type == "cuda" else []
    cne_sum = cne_w = 0.0
    exon_sum = exon_w = 0.0
    tot_sum = tot_w = 0.0

    with torch.random.fork_rng(devices=rng_devices):
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(0)
        for i, batch in enumerate(val_loader):
            if i >= args.val_batches:
                break
            tokens = batch["tokens"].to(device, non_blocking=True)
            domain = batch["domain"].to(device, non_blocking=True)
            inputs, labels, weight, present = make_masks(
                tokens, args.full_col_prob, args.token_prob,
                neighbors=neighbors, block_prob=args.block_prob,
                clades=clades, clade_prob=args.clade_prob,
                clade_keep1_prob=args.clade_keep1_prob, clade_weight=args.clade_weight,
                col_weight=args.col_weight, col_exp=args.col_exp,
                col_floor=args.col_floor, col_cov_k=args.col_cov_k,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(inputs, pairwise, present, dist_scale=dist_scale)
            loss_u = F.cross_entropy(
                logits.float().reshape(-1, VOCAB), labels.reshape(-1),
                reduction="none", ignore_index=-100,
            ).reshape_as(labels)
            is_exon = (domain == 1)[:, None, None].expand_as(weight)
            wc = weight * (~is_exon)
            we = weight * is_exon
            cne_sum += float((loss_u * wc).sum().item())
            cne_w += float(wc.sum().item())
            exon_sum += float((loss_u * we).sum().item())
            exon_w += float(we.sum().item())
            tot_sum += float((loss_u * weight).sum().item())
            tot_w += float(weight.sum().item())

    if was_training:
        model.train()
    val_cne = cne_sum / cne_w if cne_w >= 1.0 else float("nan")
    val_exon = exon_sum / exon_w if exon_w >= 1.0 else float("nan")
    if args.balanced_loss and cne_w >= 1.0 and exon_w >= 1.0:
        val_loss = 0.5 * val_cne + 0.5 * val_exon
    else:
        val_loss = tot_sum / tot_w if tot_w >= 1.0 else float("nan")
    return val_loss, val_cne, val_exon


# ---------------------------------------------------------------- training
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", type=Path, required=True,
                        help="window store (or CNE stream when --exon-store is set)")
    parser.add_argument("--exon-store", type=Path, default=None,
                        help="optional Exon store for dual-stream sampling (no mixed .npy needed)")
    parser.add_argument("--exon-frac", type=float, default=0.5,
                        help="fraction of each batch taken from --exon-store (default: 0.5)")
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--epochs", type=float, default=0.0,
                        help="if > 0, overrides --steps using dataset size / effective batch")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dist-scale", type=float, default=None,
                        help="fixed phylogenetic distance scale (default: full pairwise.max())")
    parser.add_argument("--max-species", type=int, default=0,
                        help="clade-balanced species subsampling per step (0 = use all species)")
    parser.add_argument("--full-col-prob", type=float, default=0.035)
    parser.add_argument("--token-prob", type=float, default=0.12)
    parser.add_argument("--neighbor-k", type=int, default=0,
                        help="mask the anchor plus its k nearest relatives (0 = off)")
    parser.add_argument("--block-prob", type=float, default=0.0,
                        help="probability of applying a neighbour block at a position")
    parser.add_argument("--clades", type=Path, default=None,
                        help="(C, N) bool npy of clades; masked whole to block in-clade copying")
    parser.add_argument("--clade-prob", type=float, default=0.0)
    parser.add_argument("--clade-keep1-prob", type=float, default=0.0,
                        help="mask all but one member of each clade so the rest must be inferred")
    parser.add_argument("--col-weight", action="store_true",
                        help="weight columns by (1 - entropy)^k + floor (conservation focus)")
    parser.add_argument("--col-exp", type=float, default=3.0)
    parser.add_argument("--col-floor", type=float, default=0.1)
    parser.add_argument("--col-cov-k", type=float, default=4.0,
                        help="coverage damping: confidence = n/(n+k)")
    parser.add_argument("--clade-weight", action="store_true",
                        help="weight masked tokens by 1/clade_size (one vote per lineage)")
    parser.add_argument("--balanced-loss", action="store_true",
                        help="0.5*L_cne + 0.5*L_exon instead of one pooled mean")
    parser.add_argument("--phase2-step", type=int, default=0,
                        help="switch to --phase2-store at this step (0 = never)")
    parser.add_argument("--phase2-store", type=Path, default=None)
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile the model (about 1.5x faster on a 3090)")
    parser.add_argument("--val-every", type=int, default=5000,
                        help="run deterministic validation every N steps (0 = off)")
    parser.add_argument("--val-batches", type=int, default=128,
                        help="number of validation batches per eval on rank 0")
    parser.add_argument("--save-every", type=int, default=20000,
                        help="save periodic checkpoint every N steps (0 = off)")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    pairwise_cpu = torch.tensor(np.load(args.phylo / "pairwise.npy"), dtype=torch.float32)
    if not torch.isfinite(pairwise_cpu).all():
        raise ValueError(f"Non-finite values in {args.phylo / 'pairwise.npy'}")
    pairwise = pairwise_cpu.to(device)
    n_species = pairwise.shape[0]
    if args.dist_scale is None:
        args.dist_scale = DEFAULT_DIST_SCALE
    dist_scale = float(args.dist_scale)

    neighbors = None
    if args.neighbor_k > 0:
        order = torch.argsort(pairwise, dim=1)
        neighbors = order[:, 1 : args.neighbor_k + 1].contiguous()

    clades = None
    if args.clades is not None and (
        args.clade_prob > 0 or args.clade_keep1_prob > 0 or args.clade_weight or args.max_species > 0
    ):
        clades = torch.from_numpy(np.load(args.clades)).bool()
        if rank == 0:
            sizes = clades.sum(1).tolist()
            print(f"clades: {clades.shape[0]} groups, sizes {sorted(sizes, reverse=True)}", flush=True)

    dual_stream = args.exon_store is not None
    if dual_stream:
        if args.batch < 2:
            raise SystemExit("--exon-store requires --batch >= 2")
        dataset = WindowDataset(args.store, "train", default_domain=0)
        exon_dataset = WindowDataset(args.exon_store, "train", default_domain=1)
        n_exon = max(1, min(args.batch - 1, round(args.batch * args.exon_frac)))
        n_cne = args.batch - n_exon
        total_windows = len(dataset) + len(exon_dataset)
    else:
        dataset = WindowDataset(args.store, "train")
        exon_dataset = None
        n_cne, n_exon = args.batch, 0
        total_windows = len(dataset)

    eff_batch = args.batch * args.grad_accum * world_size
    if args.epochs > 0:
        args.steps = max(1, math.ceil(args.epochs * total_windows / eff_batch))
    else:
        args.epochs = round(args.steps * eff_batch / max(1, total_windows), 3)

    val_loader = None
    if rank == 0 and args.val_every > 0:
        if dual_stream and (args.store / "validation.npy").exists() and (args.exon_store / "validation.npy").exists():
            val_cne_ds = WindowDataset(args.store, "validation", default_domain=0)
            val_exon_ds = WindowDataset(args.exon_store, "validation", default_domain=1)
            val_ds = ConcatDataset([val_cne_ds, val_exon_ds])
            val_domain = np.concatenate([val_cne_ds.domain, val_exon_ds.domain])
            val_idx = make_val_indices(val_domain, args.val_batches * args.batch, seed=0)
            val_loader = DataLoader(
                Subset(val_ds, val_idx), batch_size=args.batch, shuffle=False, num_workers=2,
                pin_memory=True, drop_last=False,
            )
        elif (args.store / "validation.npy").exists():
            val_ds = WindowDataset(args.store, "validation")
            val_idx = make_val_indices(val_ds.domain, args.val_batches * args.batch, seed=0)
            val_loader = DataLoader(
                Subset(val_ds, val_idx), batch_size=args.batch, shuffle=False, num_workers=2,
                pin_memory=True, drop_last=False,
            )

    if dual_stream:
        sampler = DistributedSampler(dataset, shuffle=True, drop_last=True)
        loader = DataLoader(
            dataset, batch_size=n_cne, sampler=sampler, num_workers=2,
            pin_memory=True, drop_last=True, persistent_workers=True,
        )
        exon_sampler = DistributedSampler(exon_dataset, shuffle=True, drop_last=True)
        exon_loader = DataLoader(
            exon_dataset, batch_size=n_exon, sampler=exon_sampler, num_workers=2,
            pin_memory=True, drop_last=True, persistent_workers=True,
        )
    else:
        sampler = DistributedSampler(dataset, shuffle=True, drop_last=True)
        loader = DataLoader(
            dataset, batch_size=args.batch, sampler=sampler, num_workers=4,
            pin_memory=True, drop_last=True, persistent_workers=True,
        )
        exon_sampler = exon_loader = None

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
        stream_msg = (
            f"dual-stream cne={len(dataset):,} ({n_cne}/b) + exon={len(exon_dataset):,} ({n_exon}/b)"
            if dual_stream else f"{len(dataset):,} windows"
        )
        print(
            f"train: {stream_msg}, {n_species} species"
            + (f" (subsampled {args.max_species}/step)" if 0 < args.max_species < n_species else "")
            + f", eff_batch={eff_batch}, steps={args.steps} ({args.epochs:.2f} ep)"
            + f", dist_scale={dist_scale:.4f}",
            flush=True,
        )

    model = AxialMSA(n_species, dataset.windows.shape[1], dim=args.dim,
                     heads=args.heads, layers=args.layers).to(device)
    if args.compile:
        torch.set_float32_matmul_precision("high")
    model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    if args.compile:
        # Use default Inductor fusion mode so grad_accum > 1 never trips CUDAGraph buffer reuse.
        compile_mode = "reduce-overhead" if args.grad_accum <= 1 else "default"
        model.module = torch.compile(model.module, mode=compile_mode)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01, fused=torch.cuda.is_available()
    )

    def unwrap(module):
        module = getattr(module, "module", module)
        return getattr(module, "_orig_mod", module)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * step / max(1, args.warmup)
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * progress))

    use_subsample = 0 < args.max_species < n_species
    sub_gen = torch.Generator().manual_seed(12345 + rank)
    best_val = float("inf")
    step = 0
    t0 = time.time()
    it = iter(loader)
    exon_it = iter(exon_loader) if dual_stream else None
    cne_epoch = exon_epoch = 0
    windows_seen = 0
    while step < args.steps:
        if args.phase2_step and step == args.phase2_step:
            if rank == 0:
                print(f"step {step}: switching to phase2 store {args.phase2_store}", flush=True)
            dual_stream = False
            exon_it = exon_loader = exon_sampler = None
            del loader, it
            import gc
            gc.collect()
            dataset = WindowDataset(args.phase2_store, "train", default_domain=1)
            sampler = DistributedSampler(dataset, shuffle=True, drop_last=True)
            sampler.set_epoch(1)
            loader = DataLoader(
                dataset, batch_size=args.batch, sampler=sampler, num_workers=4,
                pin_memory=True, drop_last=True, persistent_workers=False,
            )
            it = iter(loader)

        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        l_cne_vals: list[float] = []
        l_exon_vals: list[float] = []
        for accum_idx in range(args.grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                cne_epoch += 1
                sampler.set_epoch(cne_epoch)
                it = iter(loader)
                batch = next(it)
            if dual_stream:
                try:
                    ebatch = next(exon_it)
                except StopIteration:
                    exon_epoch += 1
                    exon_sampler.set_epoch(exon_epoch)
                    exon_it = iter(exon_loader)
                    ebatch = next(exon_it)
                batch = {
                    "tokens": torch.cat([batch["tokens"], ebatch["tokens"]], dim=0),
                    "domain": torch.cat([batch["domain"], ebatch["domain"]], dim=0),
                }
            windows_seen += eff_batch // args.grad_accum
            tokens = batch["tokens"].to(device, non_blocking=True)
            domain = batch["domain"].to(device, non_blocking=True) if "domain" in batch else None

            if use_subsample:
                idx_cpu = sample_species_indices(
                    n_species, args.max_species, clades, generator=sub_gen, pairwise_cpu=pairwise_cpu
                )
                idx = idx_cpu.to(device, non_blocking=True)
                tokens = tokens.index_select(2, idx)
                pw_step = pairwise.index_select(0, idx).index_select(1, idx)
                cl_step = clades.index_select(1, idx_cpu) if clades is not None else None
                nb_step = None
                if args.neighbor_k > 0:
                    k_eff = min(args.neighbor_k, pw_step.shape[0] - 1)
                    nb_step = torch.argsort(pw_step, dim=1)[:, 1 : k_eff + 1].contiguous()
            else:
                pw_step = pairwise
                cl_step = clades
                nb_step = neighbors

            inputs, labels, weight, present = make_masks(
                tokens, args.full_col_prob, args.token_prob,
                neighbors=nb_step, block_prob=args.block_prob,
                clades=cl_step, clade_prob=args.clade_prob,
                clade_keep1_prob=args.clade_keep1_prob, clade_weight=args.clade_weight,
                col_weight=args.col_weight, col_exp=args.col_exp,
                col_floor=args.col_floor, col_cov_k=args.col_cov_k,
            )
            sync_ctx = model.no_sync() if accum_idx < args.grad_accum - 1 else nullcontext()
            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(inputs, pw_step, present, dist_scale=dist_scale)
                loss, l_cne, l_exon = compute_domain_loss(
                    logits, labels, weight, domain, args.balanced_loss
                )
                (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum
            if not math.isnan(l_cne):
                l_cne_vals.append(l_cne)
            if not math.isnan(l_exon):
                l_exon_vals.append(l_exon)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        l_cne_mean = float(np.mean(l_cne_vals)) if l_cne_vals else float("nan")
        l_exon_mean = float(np.mean(l_exon_vals)) if l_exon_vals else float("nan")

        if rank == 0 and args.val_every > 0 and val_loader is not None and step > 0 and step % args.val_every == 0:
            # use unwrapped eager module so validation works on full N even under torch.compile + subsampling
            val_loss, val_cne, val_exon = evaluate(
                unwrap(model), val_loader, pairwise, dist_scale, device, args, neighbors, clades
            )
            improved = val_loss < best_val
            if improved:
                best_val = val_loss
                torch.save(unwrap(model).state_dict(), args.out / "best.pt")
            print(
                f"VAL step {step} loss {val_loss:.4f} cne {val_cne:.4f} exon {val_exon:.4f}"
                + (" *best*" if improved else ""),
                flush=True,
            )

        if rank == 0 and args.save_every > 0 and step > 0 and step % args.save_every == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save(unwrap(model).state_dict(), args.out / f"checkpoint-{step}.pt")
        if rank == 0 and step % args.log_every == 0:
            extra = ""
            if args.balanced_loss:
                extra = f" L_cne {l_cne_mean:.4f} L_exon {l_exon_mean:.4f}"
            ep_now = (step + 1) * eff_batch / max(1, total_windows)
            print(
                f"step {step} ep {ep_now:.2f} loss {step_loss:.4f}{extra} "
                f"lr {lr_at(step):.2e} {time.time()-t0:.0f}s",
                flush=True,
            )
        step += 1

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save(unwrap(model).state_dict(), args.out / "model.pt")
        (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
        print("saved", args.out / "model.pt", f"(best_val={best_val:.4f})", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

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
from metazoangpn.training.mask import make_clean_query_masks, make_masks


class ResumableDistributedSampler(DistributedSampler):
    """DistributedSampler with a one-shot per-rank sample offset for exact resume."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.start_offset = 0

    def set_start_offset(self, offset: int) -> None:
        self.start_offset = max(0, int(offset))

    def __iter__(self):
        indices = list(super().__iter__())
        if self.start_offset > 0:
            indices = indices[self.start_offset :]
            self.start_offset = 0
        return iter(indices)


class WindowDataset(Dataset):
    """Windows plus a per-window domain tag (0 = CNE, 1 = exon).

    Returns ``uint8`` tokens (1/8 the memory and H2D bandwidth of ``int64``);
    callers cast ``.long()`` on device.  Stores without a ``category`` column
    fall back to ``default_domain`` (the exon-only phase uses 1).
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
        # Keep uint8 through DataLoader IPC / /dev/shm / pin_memory; cast .long() on GPU.
        tokens = np.array(self.windows[index], dtype=np.uint8, copy=True)  # (L, N)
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


def build_fps_table(
    n_species: int,
    max_species: int,
    pairwise_np: np.ndarray,
    table_size: int = 10000,
    seed: int = 12345,
) -> np.ndarray:
    """Precompute ``table_size`` randomized farthest-point species subsets.

    Eliminates the per-microbatch Python loop and ``.item()`` syncs during
    training while preserving the exact ``d_min^2`` diversity distribution.
    """
    rng = np.random.default_rng(seed)
    pw = np.maximum(np.asarray(pairwise_np, dtype=np.float64), 0.0)
    table = np.empty((table_size, max_species), dtype=np.int64)
    all_idx = np.arange(n_species, dtype=np.int64)
    for r in range(table_size):
        chosen = np.empty(max_species, dtype=np.int64)
        used = np.zeros(n_species, dtype=bool)
        first = int(rng.integers(0, n_species))
        chosen[0] = first
        used[first] = True
        min_d = pw[:, first].copy()
        min_d[used] = 0.0
        for c in range(1, max_species):
            w = min_d * min_d
            s = w.sum()
            if s <= 1e-12:
                pool = all_idx[~used]
                pick = int(rng.choice(pool))
            else:
                cdf = np.cumsum(w / s)
                cdf[-1] = 1.0
                pick = int(np.searchsorted(cdf, rng.random(), side="right"))
                if pick >= n_species or used[pick]:
                    pick = int(rng.choice(all_idx[~used]))
            chosen[c] = pick
            used[pick] = True
            np.minimum(min_d, pw[:, pick], out=min_d)
            min_d[used] = 0.0
        chosen.sort()
        table[r] = chosen
    return table


def compute_domain_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weight: torch.Tensor,
    domain: torch.Tensor | None,
    balanced_loss: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weighted MLM cross-entropy, optionally balanced 0.5/0.5 across CNE and exon.

    Accepts either flat masked tensors ``(K, V)`` / ``(K,)`` or full
    ``(B, L, N, V)`` / ``(B, L, N)``.  Completely GPU-resident and branchless
    (zero ``.item()`` / ``float()`` syncs; safe under DDP and ``torch.compile``
    even when a microbatch happens to contain only one domain).

    Returns ``(loss, l_cne, l_exon)`` as 0-D tensors (``nan`` for an empty domain).
    """
    logits_f = logits.float().reshape(-1, VOCAB)
    labels_f = labels.reshape(-1)
    weight_f = weight.float().reshape(-1)
    loss_u = F.cross_entropy(logits_f, labels_f, reduction="none", ignore_index=-100)

    nan_t = torch.full((), float("nan"), dtype=torch.float32, device=logits.device)
    if balanced_loss and domain is not None:
        if domain.dim() == 1 and weight.dim() == 3:
            is_exon = (domain == 1)[:, None, None].expand_as(weight).reshape(-1)
        else:
            is_exon = (domain == 1).reshape(-1)
        w_cne = weight_f * (~is_exon)
        w_exon = weight_f * is_exon
        cne_denom = w_cne.sum()
        exon_denom = w_exon.sum()
        cne_loss = (loss_u * w_cne).sum() / cne_denom.clamp(min=1e-8)
        exon_loss = (loss_u * w_exon).sum() / exon_denom.clamp(min=1e-8)
        has_cne = (cne_denom > 0).to(loss_u.dtype)
        has_exon = (exon_denom > 0).to(loss_u.dtype)
        loss = (has_cne * cne_loss + has_exon * exon_loss) / (has_cne + has_exon).clamp(min=1.0)
        # Keep autograd graph connected even in the degenerate case weight_f.sum() == 0.
        loss = loss + 0.0 * logits_f.sum()
        l_cne = torch.where(cne_denom > 0, cne_loss.detach(), nan_t)
        l_exon = torch.where(exon_denom > 0, exon_loss.detach(), nan_t)
        return loss, l_cne, l_exon

    denom = weight_f.sum()
    loss = (loss_u * weight_f).sum() / denom.clamp(min=1e-8) + 0.0 * logits_f.sum()
    return loss, nan_t, nan_t


def resolve_exon_batch_split(
    batch_size: int,
    n_cne_total: int,
    n_exon_total: int,
    exon_frac: float | None,
) -> tuple[int, int, float]:
    """Compute per-microbatch ``(n_cne, n_exon, effective_exon_frac)``.

    When ``exon_frac`` is ``None``, automatically matches the natural dataset
    ratio clamped so every microbatch contains at least 1 CNE and 1 exon window.
    """
    if batch_size < 2:
        raise SystemExit("--exon-store requires --batch >= 2")
    if exon_frac is None:
        total = max(1, n_cne_total + n_exon_total)
        raw_frac = n_exon_total / total
    else:
        raw_frac = float(exon_frac)
    n_exon = max(1, min(batch_size - 1, round(batch_size * raw_frac)))
    n_cne = batch_size - n_exon
    return n_cne, n_exon, n_exon / batch_size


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
    species_stats: torch.Tensor | None = None,
) -> tuple[float, float, float]:
    """Deterministic validation loss on full species set (rank 0 helper)."""
    was_training = model.training
    model.eval()
    rng_devices = [device] if device.type == "cuda" else []
    cne_sum = cne_w = 0.0
    exon_sum = exon_w = 0.0
    tot_sum = tot_w = 0.0

    target = getattr(model, "module", model)
    eager_fh = getattr(target, "_eager_forward_hidden", None)
    compiled_fh = target.forward_hidden if eager_fh is not None else None
    if eager_fh is not None:
        # Use eager backbone on full N so validation never triggers recompilation.
        target.forward_hidden = eager_fh
    try:
        with torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(0)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(0)
            for i, batch in enumerate(val_loader):
                if i >= args.val_batches:
                    break
                tokens = batch["tokens"].to(device, non_blocking=True).long()
                domain = batch["domain"].to(device, non_blocking=True)
                deadzone_tau = float(getattr(args, "deadzone_tau", 0.0))
                mask_key_shield = bool(getattr(args, "mask_key_shield", False))
                inputs, labels, weight, present = make_masks(
                    tokens, args.full_col_prob, args.token_prob,
                    neighbors=neighbors, block_prob=args.block_prob,
                    clades=clades, clade_prob=args.clade_prob,
                    clade_keep1_prob=args.clade_keep1_prob, clade_weight=args.clade_weight,
                    col_weight=args.col_weight, col_exp=args.col_exp,
                    col_floor=args.col_floor, col_cov_k=args.col_cov_k,
                    pairwise=pairwise, deadzone_tau=deadzone_tau,
                )
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    m = weight > 0
                    logits_m = model(
                        inputs, pairwise, present, dist_scale=dist_scale,
                        species_stats=species_stats,
                        mask_key_shield=mask_key_shield,
                        deadzone_tau=deadzone_tau,
                        mask_sel=m,
                    )
                loss_u = F.cross_entropy(
                    logits_m.float(), labels[m], reduction="none", ignore_index=-100
                )
                weight_m = weight[m].float()
                is_exon_m = (domain == 1)[:, None, None].expand_as(weight)[m]
                wc = weight_m * (~is_exon_m)
                we = weight_m * is_exon_m
                cne_sum += float((loss_u * wc).sum().item())
                cne_w += float(wc.sum().item())
                exon_sum += float((loss_u * we).sum().item())
                exon_w += float(we.sum().item())
                tot_sum += float((loss_u * weight_m).sum().item())
                tot_w += float(weight_m.sum().item())
    finally:
        if compiled_fh is not None:
            target.forward_hidden = compiled_fh

    if was_training:
        model.train()
    val_cne = cne_sum / cne_w if cne_w >= 1.0 else float("nan")
    val_exon = exon_sum / exon_w if exon_w >= 1.0 else float("nan")
    if args.balanced_loss and cne_w >= 1.0 and exon_w >= 1.0:
        val_loss = 0.5 * val_cne + 0.5 * val_exon
    else:
        val_loss = tot_sum / tot_w if tot_w >= 1.0 else float("nan")
    return val_loss, val_cne, val_exon


def save_resume_checkpoint(
    path: Path,
    model_module: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    cne_epoch: int,
    exon_epoch: int,
    best_val: float,
    windows_seen: int,
    fps_cursor: int,
    cne_step_in_epoch: int = 0,
    exon_step_in_epoch: int = 0,
) -> None:
    """Save full resumable training state (kept separate from pure-weight ``best.pt``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": model_module.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": int(step),
            "cne_epoch": int(cne_epoch),
            "exon_epoch": int(exon_epoch),
            "cne_step_in_epoch": int(cne_step_in_epoch),
            "exon_step_in_epoch": int(exon_step_in_epoch),
            "best_val": float(best_val),
            "windows_seen": int(windows_seen),
            "fps_cursor": int(fps_cursor),
        },
        tmp,
    )
    os.replace(tmp, path)


def load_resume_checkpoint(
    path: Path,
    model_module: nn.Module,
    optimizer: torch.optim.Optimizer,
    rank: int = 0,
    seed: int = 0,
) -> dict:
    """Restore full resumable training state with distinct per-rank RNG phases."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "optimizer" not in ckpt:
        raise ValueError(
            f"{path} does not contain optimizer state; pass a full last.pt checkpoint to --resume"
        )
    model_module.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    next_step = int(ckpt["step"]) + 1
    phase_seed = int(seed) + next_step * 9973 + int(rank)
    torch.manual_seed(phase_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(phase_seed)
    return ckpt


# ---------------------------------------------------------------- training
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", type=Path, required=True,
                        help="window store (or CNE stream when --exon-store is set)")
    parser.add_argument("--exon-store", type=Path, default=None,
                        help="optional Exon store for dual-stream sampling (no mixed .npy needed)")
    parser.add_argument("--exon-frac", type=float, default=None,
                        help="fraction of each batch from --exon-store (default: auto from dataset ratio)")
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=None,
                        help="explicit training steps (default: computed from --epochs)")
    parser.add_argument("--epochs", type=float, default=None,
                        help="epochs to train (default: 1.0 when --steps is omitted)")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--ffn", type=int, default=2048)
    parser.add_argument("--ffn-type", choices=("gelu", "swiglu"), default="gelu")
    parser.add_argument("--fix-gap-pos", action="store_true",
                        help="keep GAP tokens at their real ungapped neighbor coord instead of pos=0")
    parser.add_argument("--multiscale-rope", action="store_true",
                        help="half heads base=64 (1-12bp codon/motif), half base=1024 (12-128bp)")
    parser.add_argument("--local-homolog-feats", action="store_true",
                        help="window-local unmasked pairwise identity/overlap + gap-edge features")
    parser.add_argument("--col-gate", action="store_true",
                        help="AlphaFold2-style sigmoid output gate on ColumnAttention")
    parser.add_argument("--col-prior", type=float, default=0.0,
                        help="Dirichlet pseudo-count per base in col_evo_ctx (0.25 recommended for v4; 0.0 keeps legacy v3)")
    parser.add_argument("--arch-v3", action="store_true",
                        help="enable all v3 upgrades (fix_gap_pos, multiscale_rope, local_homolog_feats, col_gate, swiglu; sets ffn=1280 if default)")
    parser.add_argument("--dist-scale", type=float, default=None,
                        help="fixed phylogenetic distance scale (default: DEFAULT_DIST_SCALE=1.0)")
    parser.add_argument("--max-species", type=int, default=0,
                        help="species subsampling per step (0 = use all species)")
    parser.add_argument("--fps-table-size", type=int, default=10000,
                        help="number of precomputed FPS species subsets (0 = sample dynamically)")
    parser.add_argument("--full-col-prob", type=float, default=0.035)
    parser.add_argument("--span-prob", type=float, default=0.0,
                        help="per-column start prob for contiguous full-column micro-spans (e.g. 0.005 with span 3..4)")
    parser.add_argument("--span-min", type=int, default=3)
    parser.add_argument("--span-max", type=int, default=4)
    parser.add_argument("--msa-drop-prob", type=float, default=0.0,
                        help="fraction of microbatches using diagonal column-dropout (N=1 per species in parallel)")
    parser.add_argument("--token-prob", type=float, default=0.12)
    parser.add_argument("--single-query-prob", type=float, default=0.0,
                        help="fraction of microbatches using clean-context distant-query masking (recommended: 0.10-0.15)")
    parser.add_argument("--single-query-k", type=int, default=4,
                        help="number of mutually distant query species in clean-context mode")
    parser.add_argument("--single-query-min-dist", type=float, default=0.05,
                        help="also mask sister species closer than this distance to block copying")
    parser.add_argument("--mask-key-shield", action="store_true",
                        help="shield non-self [MASK] tokens from being attended to as ColumnAttention keys")
    parser.add_argument("--deadzone-tau", type=float, default=0.0,
                        help="adaptive close-relative deadzone tau_i=min(tau, q35(d_i)) in ColumnAttention and masking (0=off)")
    parser.add_argument("--species-stats", type=Path, default=None,
                        help="optional (N, D) float32 npy of ID-free genomic stats (GC, CpG O/E, 2-mer)")
    parser.add_argument("--stats-dropout", type=float, default=0.15,
                        help="per-row dropout probability for --species-stats (0-fallback safety)")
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
    parser.add_argument("--resume", type=Path, default=None,
                        help="path to last.pt saved by --save-every to resume training")
    parser.add_argument("--seed", type=int, default=0,
                        help="base RNG seed (used for per-rank phase reset on --resume)")
    parser.add_argument("--val-every", type=int, default=5000,
                        help="run deterministic validation every N steps (0 = off)")
    parser.add_argument("--val-batches", type=int, default=128,
                        help="number of validation batches per eval on rank 0")
    parser.add_argument("--save-every", type=int, default=20000,
                        help="save periodic checkpoint & last.pt every N steps (0 = off)")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    pairwise_np = np.load(args.phylo / "pairwise.npy").astype(np.float32)
    pairwise_cpu = torch.from_numpy(pairwise_np)
    if not torch.isfinite(pairwise_cpu).all():
        raise ValueError(f"Non-finite values in {args.phylo / 'pairwise.npy'}")
    pairwise = pairwise_cpu.to(device)
    n_species = pairwise.shape[0]
    if args.dist_scale is None:
        args.dist_scale = DEFAULT_DIST_SCALE
    dist_scale = float(args.dist_scale)

    species_stats = None
    args.stats_dim = 0
    if args.species_stats is not None:
        st_np = np.load(args.species_stats).astype(np.float32)
        if st_np.shape[0] != n_species or not np.isfinite(st_np).all():
            raise ValueError(f"Invalid --species-stats {args.species_stats}: shape={st_np.shape}, expected ({n_species}, D)")
        species_stats = torch.from_numpy(st_np).to(device)
        args.stats_dim = int(st_np.shape[1])
        if rank == 0:
            print(f"species_stats: {st_np.shape} from {args.species_stats} (dropout={args.stats_dropout})", flush=True)

    neighbors = None
    if args.neighbor_k > 0:
        pw_nb = pairwise.clone()
        pw_nb.fill_diagonal_(float("inf"))
        k_eff = min(args.neighbor_k, pw_nb.shape[0] - 1)
        neighbors = torch.argsort(pw_nb, dim=1)[:, :k_eff].contiguous()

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
        dataset = WindowDataset(args.store, "train", default_domain=0)
        exon_dataset = WindowDataset(args.exon_store, "train", default_domain=1)
        exon_frac_mode = "auto" if args.exon_frac is None else "manual"
        n_cne, n_exon, eff_exon_frac = resolve_exon_batch_split(
            args.batch, len(dataset), len(exon_dataset), args.exon_frac
        )
        args.exon_frac = eff_exon_frac
        total_windows = len(dataset) + len(exon_dataset)
    else:
        dataset = WindowDataset(args.store, "train")
        exon_dataset = None
        exon_frac_mode = "single"
        n_cne, n_exon = args.batch, 0
        total_windows = len(dataset)

    eff_batch = args.batch * args.grad_accum * world_size
    if args.epochs is not None and args.epochs > 0:
        args.steps = max(1, math.ceil(args.epochs * total_windows / eff_batch))
    elif args.steps is not None:
        args.epochs = round(args.steps * eff_batch / max(1, total_windows), 3)
    else:
        args.epochs = 1.0
        args.steps = max(1, math.ceil(args.epochs * total_windows / eff_batch))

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
        sampler = ResumableDistributedSampler(dataset, shuffle=True, drop_last=True)
        loader = DataLoader(
            dataset, batch_size=n_cne, sampler=sampler, num_workers=2,
            pin_memory=True, drop_last=True, persistent_workers=True,
        )
        exon_sampler = ResumableDistributedSampler(exon_dataset, shuffle=True, drop_last=True)
        exon_loader = DataLoader(
            exon_dataset, batch_size=n_exon, sampler=exon_sampler, num_workers=2,
            pin_memory=True, drop_last=True, persistent_workers=True,
        )
    else:
        sampler = ResumableDistributedSampler(dataset, shuffle=True, drop_last=True)
        loader = DataLoader(
            dataset, batch_size=args.batch, sampler=sampler, num_workers=4,
            pin_memory=True, drop_last=True, persistent_workers=True,
        )
        exon_sampler = exon_loader = None

    use_subsample = 0 < args.max_species < n_species
    fps_table_gpu = None
    if use_subsample and clades is None and args.fps_table_size > 0:
        t_fps = time.time()
        fps_np = build_fps_table(
            n_species, args.max_species, pairwise_np,
            table_size=args.fps_table_size, seed=12345 + rank,
        )
        fps_table_gpu = torch.from_numpy(fps_np).to(device)
        if rank == 0:
            print(f"precomputed FPS table: {fps_np.shape} in {time.time() - t_fps:.2f}s", flush=True)

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
        stream_msg = (
            f"dual-stream cne={len(dataset):,} ({n_cne}/b) + exon={len(exon_dataset):,} ({n_exon}/b)"
            f" [exon_frac={args.exon_frac:.3f} {exon_frac_mode}]"
            if dual_stream else f"{len(dataset):,} windows"
        )
        print(
            f"train: {stream_msg}, {n_species} species"
            + (f" (subsampled {args.max_species}/step)" if use_subsample else "")
            + f", eff_batch={eff_batch}, steps={args.steps} ({args.epochs:.2f} ep)"
            + f", dist_scale={dist_scale:.4f}",
            flush=True,
        )

    if args.arch_v3:
        args.fix_gap_pos = True
        args.multiscale_rope = True
        args.local_homolog_feats = True
        args.col_gate = True
        args.ffn_type = "swiglu"
        if args.ffn == 2048:
            args.ffn = 1280
    raw_model = AxialMSA(
        n_species, dataset.windows.shape[1], dim=args.dim,
        heads=args.heads, layers=args.layers, ffn=args.ffn,
        stats_dim=args.stats_dim, stats_dropout=args.stats_dropout,
        fix_gap_pos=args.fix_gap_pos,
        multiscale_rope=args.multiscale_rope,
        local_homolog_feats=args.local_homolog_feats,
        col_gate=args.col_gate,
        col_prior=args.col_prior,
        ffn_type=args.ffn_type,
    ).to(device)
    if args.compile:
        torch.set_float32_matmul_precision("high")
        # Isolate Inductor/Triton cache per local rank so concurrent DDP autotune never collides.
        cache_dir = f"/tmp/torchinductor_{os.environ.get('USER', 'gpn')}_r{local_rank}"
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", cache_dir)
        # Compile only the statically shaped backbone so norm/head stay inside DDP.forward.
        compile_mode = "reduce-overhead" if args.grad_accum <= 1 else "default"
        raw_model._eager_forward_hidden = raw_model.forward_hidden
        raw_model.forward_hidden = torch.compile(raw_model.forward_hidden, mode=compile_mode)
    model = nn.parallel.DistributedDataParallel(raw_model, device_ids=[local_rank])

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

    sub_gen = torch.Generator().manual_seed(12345 + rank)
    best_val = float("inf")
    step = 0
    cne_epoch = exon_epoch = 0
    cne_step_in_epoch = exon_step_in_epoch = 0
    windows_seen = 0
    fps_cursor = 0

    if args.resume is not None:
        ckpt = load_resume_checkpoint(
            args.resume, unwrap(model), optimizer, rank=rank, seed=args.seed
        )
        step = int(ckpt["step"]) + 1
        cne_epoch = int(ckpt.get("cne_epoch", 0))
        exon_epoch = int(ckpt.get("exon_epoch", 0))
        cne_step_in_epoch = int(ckpt.get("cne_step_in_epoch", 0))
        exon_step_in_epoch = int(ckpt.get("exon_step_in_epoch", 0))
        best_val = float(ckpt.get("best_val", float("inf")))
        windows_seen = int(ckpt.get("windows_seen", 0))
        fps_cursor = int(ckpt.get("fps_cursor", 0))
        sampler.set_epoch(cne_epoch)
        sampler.set_start_offset(cne_step_in_epoch * n_cne)
        if exon_sampler is not None:
            exon_sampler.set_epoch(exon_epoch)
            exon_sampler.set_start_offset(exon_step_in_epoch * n_exon)
        if rank == 0:
            print(
                f"resumed from {args.resume} at step={step} cne_ep={cne_epoch} (+{cne_step_in_epoch}) "
                f"exon_ep={exon_epoch} (+{exon_step_in_epoch}) best_val={best_val:.4f}",
                flush=True,
            )

    t0 = time.time()
    it = iter(loader)
    exon_it = iter(exon_loader) if dual_stream else None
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

        step_loss_t = torch.zeros((), dtype=torch.float32, device=device)
        l_cne_sum_t = torch.zeros((), dtype=torch.float32, device=device)
        l_cne_cnt_t = torch.zeros((), dtype=torch.float32, device=device)
        l_exon_sum_t = torch.zeros((), dtype=torch.float32, device=device)
        l_exon_cnt_t = torch.zeros((), dtype=torch.float32, device=device)
        for accum_idx in range(args.grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                cne_epoch += 1
                cne_step_in_epoch = 0
                sampler.set_epoch(cne_epoch)
                it = iter(loader)
                batch = next(it)
            cne_step_in_epoch += 1
            if dual_stream:
                try:
                    ebatch = next(exon_it)
                except StopIteration:
                    exon_epoch += 1
                    exon_step_in_epoch = 0
                    exon_sampler.set_epoch(exon_epoch)
                    exon_it = iter(exon_loader)
                    ebatch = next(exon_it)
                exon_step_in_epoch += 1
                batch = {
                    "tokens": torch.cat([batch["tokens"], ebatch["tokens"]], dim=0),
                    "domain": torch.cat([batch["domain"], ebatch["domain"]], dim=0),
                }
            windows_seen += eff_batch // args.grad_accum
            tokens = batch["tokens"].to(device, non_blocking=True).long()
            domain = batch["domain"].to(device, non_blocking=True) if "domain" in batch else None

            if use_subsample:
                if fps_table_gpu is not None:
                    idx = fps_table_gpu[fps_cursor % fps_table_gpu.shape[0]]
                    fps_cursor += 1
                    cl_step = None
                else:
                    idx_cpu = sample_species_indices(
                        n_species, args.max_species, clades, generator=sub_gen, pairwise_cpu=pairwise_cpu
                    )
                    idx = idx_cpu.to(device, non_blocking=True)
                    cl_step = clades.index_select(1, idx_cpu) if clades is not None else None
                tokens = tokens.index_select(2, idx)
                pw_step = pairwise.index_select(0, idx).index_select(1, idx)
                st_step = species_stats.index_select(0, idx) if species_stats is not None else None
                nb_step = None
                if args.neighbor_k > 0:
                    pw_nb = pw_step.clone()
                    pw_nb.fill_diagonal_(float("inf"))
                    k_eff = min(args.neighbor_k, pw_nb.shape[0] - 1)
                    nb_step = torch.argsort(pw_nb, dim=1)[:, :k_eff].contiguous()
            else:
                pw_step = pairwise
                st_step = species_stats
                cl_step = clades
                nb_step = neighbors

            use_msa_drop = (
                args.msa_drop_prob > 0.0
                and float(torch.rand((), generator=sub_gen).item()) < args.msa_drop_prob
            )
            msa_drop_mask = (
                torch.full((tokens.shape[0],), use_msa_drop, dtype=torch.bool, device=device)
                if args.msa_drop_prob > 0.0
                else None
            )
            use_clean_q = (
                (not use_msa_drop)
                and args.single_query_prob > 0.0
                and float(torch.rand((), generator=sub_gen).item()) < args.single_query_prob
            )
            if use_clean_q:
                inputs, labels, weight, present = make_clean_query_masks(
                    tokens, pw_step,
                    query_k=args.single_query_k,
                    token_prob=args.token_prob,
                    min_dist=args.single_query_min_dist,
                    col_weight=args.col_weight, col_exp=args.col_exp,
                    col_floor=args.col_floor, col_cov_k=args.col_cov_k,
                    deadzone_tau=args.deadzone_tau,
                )
            else:
                inputs, labels, weight, present = make_masks(
                    tokens, args.full_col_prob, args.token_prob,
                    neighbors=nb_step, block_prob=args.block_prob,
                    clades=cl_step, clade_prob=args.clade_prob,
                    clade_keep1_prob=args.clade_keep1_prob, clade_weight=args.clade_weight,
                    col_weight=args.col_weight, col_exp=args.col_exp,
                    col_floor=args.col_floor, col_cov_k=args.col_cov_k,
                    pairwise=pw_step, deadzone_tau=args.deadzone_tau,
                    span_prob=args.span_prob, span_min=args.span_min, span_max=args.span_max,
                )
            sync_ctx = model.no_sync() if accum_idx < args.grad_accum - 1 else nullcontext()
            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # Run norm + head + fp32 CE only on masked positions (~15%) inside DDP.forward.
                    m = weight > 0
                    logits_m = model(
                        inputs, pw_step, present, dist_scale=dist_scale,
                        species_stats=st_step,
                        mask_key_shield=args.mask_key_shield,
                        deadzone_tau=args.deadzone_tau,
                        msa_drop_mask=msa_drop_mask,
                        mask_sel=m,
                    )
                    labels_m = labels[m]
                    weight_m = weight[m]
                    dom_m = domain[:, None, None].expand_as(weight)[m] if domain is not None else None
                loss, l_cne, l_exon = compute_domain_loss(
                    logits_m, labels_m, weight_m, dom_m, args.balanced_loss
                )
                (loss / args.grad_accum).backward()
            step_loss_t = step_loss_t + loss.detach() / args.grad_accum
            cne_ok = ~torch.isnan(l_cne)
            exon_ok = ~torch.isnan(l_exon)
            l_cne_sum_t = l_cne_sum_t + torch.where(cne_ok, l_cne, torch.zeros_like(l_cne))
            l_cne_cnt_t = l_cne_cnt_t + cne_ok.to(l_cne_cnt_t.dtype)
            l_exon_sum_t = l_exon_sum_t + torch.where(exon_ok, l_exon, torch.zeros_like(l_exon))
            l_exon_cnt_t = l_exon_cnt_t + exon_ok.to(l_exon_cnt_t.dtype)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if rank == 0 and args.val_every > 0 and val_loader is not None and step > 0 and step % args.val_every == 0:
            # use unwrapped eager module so validation works on full N even under torch.compile + subsampling
            val_loss, val_cne, val_exon = evaluate(
                unwrap(model), val_loader, pairwise, dist_scale, device, args, neighbors, clades,
                species_stats=species_stats,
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
            save_resume_checkpoint(
                args.out / "last.pt", unwrap(model), optimizer,
                step, cne_epoch, exon_epoch, best_val, windows_seen, fps_cursor,
                cne_step_in_epoch=cne_step_in_epoch, exon_step_in_epoch=exon_step_in_epoch,
            )
        if rank == 0 and step % args.log_every == 0:
            step_loss = float(step_loss_t.item())
            extra = ""
            if args.balanced_loss:
                cne_cnt = float(l_cne_cnt_t.item())
                exon_cnt = float(l_exon_cnt_t.item())
                l_cne_mean = float(l_cne_sum_t.item()) / cne_cnt if cne_cnt > 0 else float("nan")
                l_exon_mean = float(l_exon_sum_t.item()) / exon_cnt if exon_cnt > 0 else float("nan")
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
        save_resume_checkpoint(
            args.out / "last.pt", unwrap(model), optimizer,
            max(0, step - 1), cne_epoch, exon_epoch, best_val, windows_seen, fps_cursor,
            cne_step_in_epoch=cne_step_in_epoch, exon_step_in_epoch=exon_step_in_epoch,
        )
        (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
        print("saved", args.out / "model.pt", f"(best_val={best_val:.4f})", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

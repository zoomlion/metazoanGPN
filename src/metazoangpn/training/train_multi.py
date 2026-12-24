"""Train one symmetric Axial model across multiple clade panels.

Homogeneous-panel microbatches:
  - Every microbatch is drawn from a single panel, while each optimizer step
    (``world_size * grad_accum`` microbatches) naturally mixes all panels
    according to ``p_i ∝ w_i * N_i^alpha``.
  - ``pairwise``, ``fps_table``, and optional ``species_stats`` stay resident
    on GPU per panel (zero per-sample copying).
  - With a fixed ``--max-species`` (e.g. 32 in Stage 1, 50 in WSD decay),
    ``torch.compile`` compiles ``forward_hidden`` once for a single static
    shape across every panel.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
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
from torch.utils.data import ConcatDataset, DataLoader, Subset

from metazoangpn.config.paths import PROJECT_ROOT
from metazoangpn.data.panels import (
    GAP,
    Panel,
    compute_panel_probs,
    load_panel_manifest,
)
from metazoangpn.models.axial import AxialMSA, DEFAULT_DIST_SCALE, VOCAB
from metazoangpn.training.mask import make_clean_query_masks, make_masks
from metazoangpn.training.train_mlm import (
    ResumableDistributedSampler,
    WindowDataset,
    build_fps_table,
    compute_domain_loss,
    make_val_indices,
    resolve_exon_batch_split,
)


def lr_schedule_value(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup: int,
    schedule: str = "wsd",
    decay_frac: float = 0.15,
    min_lr_frac: float = 0.1,
) -> float:
    """Compute learning rate for ``cosine`` or ``wsd`` (warmup-stable-decay)."""
    if step < warmup:
        return base_lr * step / max(1, warmup)
    if schedule == "cosine":
        progress = (step - warmup) / max(1, total_steps - warmup)
        return base_lr * (min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * progress)))
    # WSD: constant peak LR until decay_start, then smooth cosine decay to min_lr_frac * base_lr
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    decay_start = max(warmup, total_steps - decay_steps)
    if step < decay_start:
        return base_lr
    progress = min(1.0, (step - decay_start) / max(1, total_steps - decay_start))
    return base_lr * (min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def load_state_weights(path: Path, model: nn.Module) -> None:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if any(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)


@dataclass
class PanelState:
    panel: Panel
    n_species: int
    total_windows: int
    dual_stream: bool
    n_cne: int
    n_exon: int
    pairwise: torch.Tensor
    species_stats: torch.Tensor | None
    fps_table_gpu: torch.Tensor | None
    cne_sampler: ResumableDistributedSampler
    cne_loader: DataLoader
    cne_it: object
    exon_sampler: ResumableDistributedSampler | None
    exon_loader: DataLoader | None
    exon_it: object | None
    val_loader: DataLoader | None
    cne_epoch: int = 0
    exon_epoch: int = 0
    cne_step_in_epoch: int = 0
    exon_step_in_epoch: int = 0
    fps_cursor: int = 0

    def next_batch(self) -> dict[str, torch.Tensor]:
        try:
            batch = next(self.cne_it)
        except StopIteration:
            self.cne_epoch += 1
            self.cne_step_in_epoch = 0
            self.cne_sampler.set_epoch(self.cne_epoch)
            self.cne_it = iter(self.cne_loader)
            batch = next(self.cne_it)
        self.cne_step_in_epoch += 1
        if self.dual_stream and self.exon_it is not None:
            try:
                ebatch = next(self.exon_it)
            except StopIteration:
                self.exon_epoch += 1
                self.exon_step_in_epoch = 0
                assert self.exon_sampler is not None and self.exon_loader is not None
                self.exon_sampler.set_epoch(self.exon_epoch)
                self.exon_it = iter(self.exon_loader)
                ebatch = next(self.exon_it)
            self.exon_step_in_epoch += 1
            batch = {
                "tokens": torch.cat([batch["tokens"], ebatch["tokens"]], dim=0),
                "domain": torch.cat([batch["domain"], ebatch["domain"]], dim=0),
            }
        return batch

    def cursor_dict(self) -> dict[str, int]:
        return {
            "cne_epoch": self.cne_epoch,
            "exon_epoch": self.exon_epoch,
            "cne_step_in_epoch": self.cne_step_in_epoch,
            "exon_step_in_epoch": self.exon_step_in_epoch,
            "fps_cursor": self.fps_cursor,
        }

    def restore_cursor(self, d: dict[str, int]) -> None:
        self.cne_epoch = int(d.get("cne_epoch", 0))
        self.exon_epoch = int(d.get("exon_epoch", 0))
        self.cne_step_in_epoch = int(d.get("cne_step_in_epoch", 0))
        self.exon_step_in_epoch = int(d.get("exon_step_in_epoch", 0))
        self.fps_cursor = int(d.get("fps_cursor", 0))
        self.cne_sampler.set_epoch(self.cne_epoch)
        self.cne_sampler.set_start_offset(self.cne_step_in_epoch * self.n_cne)
        self.cne_it = iter(self.cne_loader)
        if self.exon_sampler is not None and self.exon_loader is not None:
            self.exon_sampler.set_epoch(self.exon_epoch)
            self.exon_sampler.set_start_offset(self.exon_step_in_epoch * self.n_exon)
            self.exon_it = iter(self.exon_loader)


def compute_neighbors(
    pw: torch.Tensor,
    k: int,
    valid_n: int | None = None,
) -> torch.Tensor | None:
    """Return ``(N, k_eff)`` nearest-neighbor indices excluding self and padded rows."""
    n = pw.shape[0]
    if k <= 0 or n <= 1:
        return None
    eff_valid = n if valid_n is None else min(int(valid_n), n)
    if eff_valid <= 1:
        return None
    k_eff = min(int(k), eff_valid - 1)
    work = pw.clone()
    work.fill_diagonal_(float("inf"))
    if eff_valid < n:
        work[:, eff_valid:] = float("inf")
    return torch.argsort(work, dim=1)[:, :k_eff].contiguous()


def _pad_to_max_species(
    tokens: torch.Tensor,
    pw: torch.Tensor,
    stats: torch.Tensor | None,
    target_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Pad a panel with ``N < target_n`` to ``target_n`` so compiled shape stays fixed."""
    n = tokens.shape[2]
    if n >= target_n:
        return tokens, pw, stats
    pad = target_n - n
    tokens = F.pad(tokens, (0, pad), value=GAP)
    pw = F.pad(pw, (0, pad, 0, pad), value=0.0)
    if stats is not None:
        stats = F.pad(stats, (0, 0, 0, pad), value=0.0)
    return tokens, pw, stats


@torch.no_grad()
def evaluate_panels(
    model: nn.Module,
    states: list[PanelState],
    dist_scale: float,
    fixed_n: int,
    device: torch.device,
    args: argparse.Namespace,
) -> float:
    was_training = model.training
    model.eval()
    target = getattr(model, "module", model)
    eager_fh = getattr(target, "_eager_forward_hidden", None)
    compiled_fh = target.forward_hidden if eager_fh is not None else None
    if eager_fh is not None:
        target.forward_hidden = eager_fh

    rng_devices = [device] if device.type == "cuda" else []
    panel_vals = []
    try:
        for ps in states:
            if ps.val_loader is None:
                continue
            cne_sum = cne_w = exon_sum = exon_w = tot_sum = tot_w = 0.0
            with torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(0)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(0)
                for i, batch in enumerate(ps.val_loader):
                    if i >= args.val_batches:
                        break
                    tokens = batch["tokens"].to(device, non_blocking=True).long()
                    domain = batch["domain"].to(device, non_blocking=True)
                    if ps.n_species > fixed_n and ps.fps_table_gpu is not None:
                        idx = ps.fps_table_gpu[i % ps.fps_table_gpu.shape[0]]
                        tokens = tokens.index_select(2, idx)
                        pw_val = ps.pairwise.index_select(0, idx).index_select(1, idx)
                        st_val = ps.species_stats.index_select(0, idx) if ps.species_stats is not None else None
                    elif ps.n_species < fixed_n:
                        tokens, pw_val, st_val = _pad_to_max_species(tokens, ps.pairwise, ps.species_stats, fixed_n)
                    else:
                        pw_val = ps.pairwise
                        st_val = ps.species_stats
                    deadzone_tau = float(getattr(args, "deadzone_tau", 0.0))
                    mask_key_shield = bool(getattr(args, "mask_key_shield", False))
                    inputs, labels, weight, present = make_masks(
                        tokens, args.full_col_prob, args.token_prob,
                        pairwise=pw_val, deadzone_tau=deadzone_tau,
                    )
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        m = weight > 0
                        logits_m = model(
                            inputs, pw_val, present,
                            dist_scale=dist_scale, species_stats=st_val,
                            mask_key_shield=mask_key_shield,
                            deadzone_tau=deadzone_tau,
                            mask_sel=m,
                        )
                    loss_u = F.cross_entropy(logits_m.float(), labels[m], reduction="none", ignore_index=-100)
                    wm = weight[m].float()
                    is_ex = (domain == 1)[:, None, None].expand_as(weight)[m]
                    wc, we = wm * (~is_ex), wm * is_ex
                    cne_sum += float((loss_u * wc).sum().item())
                    cne_w += float(wc.sum().item())
                    exon_sum += float((loss_u * we).sum().item())
                    exon_w += float(we.sum().item())
                    tot_sum += float((loss_u * wm).sum().item())
                    tot_w += float(wm.sum().item())
            vc = cne_sum / cne_w if cne_w >= 1.0 else float("nan")
            ve = exon_sum / exon_w if exon_w >= 1.0 else float("nan")
            if args.balanced_loss and cne_w >= 1.0 and exon_w >= 1.0:
                vl = 0.5 * vc + 0.5 * ve
            else:
                vl = tot_sum / tot_w if tot_w >= 1.0 else float("nan")
            panel_vals.append((ps.panel.name, vl, vc, ve))
    finally:
        if compiled_fh is not None:
            target.forward_hidden = compiled_fh
        if was_training:
            model.train()

    if panel_vals:
        mean_vl = float(np.mean([v[1] for v in panel_vals if not math.isnan(v[1])]))
        msg = " | ".join(f"{n}={vl:.4f}(c={vc:.4f},e={ve:.4f})" for n, vl, vc, ve in panel_vals)
        print(f"VAL mean={mean_vl:.4f} :: {msg}", flush=True)
        return mean_vl
    return float("nan")


def save_last_ckpt(
    path: Path,
    model_module: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val: float,
    panel_states: list[PanelState],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": model_module.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": int(step),
            "best_val": float(best_val),
            "panels": {ps.panel.name: ps.cursor_dict() for ps in panel_states},
        },
        tmp,
    )
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init-from", type=Path, default=None,
                        help="load model weights only (reset optimizer & step)")
    parser.add_argument("--resume", type=Path, default=None,
                        help="resume full model + optimizer + per-panel cursors from last.pt")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=None,
                        help="total epochs across combined windows (default: 1.0 when --steps omitted)")
    parser.add_argument("--panel-alpha", type=float, default=0.7,
                        help="power-law sampling p_i ∝ w_i * N_i^alpha")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-species", type=int, default=32,
                        help="fixed species width fed to model (0 = max panel N)")
    parser.add_argument("--fps-table-size", type=int, default=10000)
    parser.add_argument("--exon-frac", type=float, default=None,
                        help="override exon fraction for all dual-stream panels (default: auto)")
    parser.add_argument("--balanced-loss", action="store_true")
    parser.add_argument("--full-col-prob", type=float, default=0.035)
    parser.add_argument("--span-prob", type=float, default=0.0,
                        help="per-column start prob for contiguous full-column micro-spans (e.g. 0.005 with span 3..4)")
    parser.add_argument("--span-min", type=int, default=3)
    parser.add_argument("--span-max", type=int, default=4)
    parser.add_argument("--msa-drop-prob", type=float, default=0.0,
                        help="fraction of microbatches using diagonal column-dropout (N=1 per species in parallel)")
    parser.add_argument("--token-prob", type=float, default=0.12)
    parser.add_argument("--neighbor-k", type=int, default=0,
                        help="mask anchor + k nearest phylogenetic relatives together (0 = off)")
    parser.add_argument("--block-prob", type=float, default=0.0,
                        help="per-column probability of a phylogenetic neighbor block mask")
    parser.add_argument("--col-weight", action="store_true",
                        help="weight loss by column conservation (1 - normalized entropy)^col_exp")
    parser.add_argument("--col-exp", type=float, default=3.0)
    parser.add_argument("--col-floor", type=float, default=0.1)
    parser.add_argument("--col-cov-k", type=float, default=4.0)
    parser.add_argument("--single-query-prob", type=float, default=0.0)
    parser.add_argument("--single-query-k", type=int, default=4)
    parser.add_argument("--single-query-min-dist", type=float, default=0.05)
    parser.add_argument("--mask-key-shield", action="store_true",
                        help="shield non-self [MASK] tokens from being attended to as ColumnAttention keys")
    parser.add_argument("--deadzone-tau", type=float, default=0.0,
                        help="adaptive close-relative deadzone tau_i=min(tau, q35(d_i)) (0=off)")
    parser.add_argument("--stats-dropout", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--lr-schedule", choices=("wsd", "cosine"), default="wsd")
    parser.add_argument("--decay-frac", type=float, default=0.15)
    parser.add_argument("--min-lr-frac", type=float, default=0.1)
    parser.add_argument("--dist-scale", type=float, default=None)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--ffn", type=int, default=2048)
    parser.add_argument("--ffn-type", choices=("gelu", "swiglu"), default="gelu")
    parser.add_argument("--fix-gap-pos", action="store_true")
    parser.add_argument("--multiscale-rope", action="store_true")
    parser.add_argument("--local-homolog-feats", action="store_true")
    parser.add_argument("--col-gate", action="store_true")
    parser.add_argument("--col-prior", type=float, default=0.0)
    parser.add_argument("--arch-v3", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--val-every", type=int, default=5000)
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    manifest = load_panel_manifest(args.panels, PROJECT_ROOT)
    panels = manifest["train"]
    if not panels:
        raise SystemExit(f"No train panels in {args.panels}")
    if args.dist_scale is None:
        args.dist_scale = manifest.get("dist_scale") or DEFAULT_DIST_SCALE
    dist_scale = float(args.dist_scale)

    # Detect consistent stats_dim across panels (0 if none have species_stats.npy)
    stats_dims = set()
    for p in panels:
        if p.species_stats is not None and p.species_stats.is_file():
            arr = np.load(p.species_stats, mmap_mode="r")
            stats_dims.add(int(arr.shape[1]))
    if len(stats_dims) > 1:
        raise ValueError(f"Mismatched species_stats dims across panels: {stats_dims}")
    args.stats_dim = next(iter(stats_dims)) if stats_dims else 0

    # Determine fixed model species width across all panels
    max_panel_n = 0
    panel_states: list[PanelState] = []
    for p_idx, p in enumerate(panels):
        pw_np = np.load(p.phylo / "pairwise.npy").astype(np.float32)
        if not np.isfinite(pw_np).all():
            raise ValueError(f"Non-finite pairwise.npy for panel {p.name}")
        n_sp = pw_np.shape[0]
        max_panel_n = max(max_panel_n, n_sp)

        st_gpu = None
        if args.stats_dim > 0:
            if p.species_stats is not None and p.species_stats.is_file():
                st_np = np.load(p.species_stats).astype(np.float32)
                st_gpu = torch.from_numpy(st_np).to(device)
            else:
                st_gpu = torch.zeros((n_sp, args.stats_dim), dtype=torch.float32, device=device)

        dual = p.exon_store is not None
        if dual:
            cne_ds = WindowDataset(p.store, "train", default_domain=0)
            exon_ds = WindowDataset(p.exon_store, "train", default_domain=1)
            n_cne, n_exon, _ = resolve_exon_batch_split(args.batch, len(cne_ds), len(exon_ds), args.exon_frac)
            cne_s = ResumableDistributedSampler(cne_ds, shuffle=True, drop_last=True)
            exon_s = ResumableDistributedSampler(exon_ds, shuffle=True, drop_last=True)
            cne_l = DataLoader(cne_ds, batch_size=n_cne, sampler=cne_s, num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
            exon_l = DataLoader(exon_ds, batch_size=n_exon, sampler=exon_s, num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
            total_w = len(cne_ds) + len(exon_ds)
        else:
            cne_ds = WindowDataset(p.store, "train", default_domain=0)
            exon_ds = None
            n_cne, n_exon = args.batch, 0
            cne_s = ResumableDistributedSampler(cne_ds, shuffle=True, drop_last=True)
            exon_s = exon_l = None
            cne_l = DataLoader(cne_ds, batch_size=n_cne, sampler=cne_s, num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
            total_w = len(cne_ds)

        val_l = None
        if rank == 0 and args.val_every > 0:
            if dual and (p.store / "validation.npy").exists() and (p.exon_store / "validation.npy").exists():
                vc = WindowDataset(p.store, "validation", default_domain=0)
                ve = WindowDataset(p.exon_store, "validation", default_domain=1)
                vds = ConcatDataset([vc, ve])
                vdom = np.concatenate([vc.domain, ve.domain])
                vidx = make_val_indices(vdom, args.val_batches * args.batch, seed=args.seed)
                val_l = DataLoader(Subset(vds, vidx), batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=True)
            elif (p.store / "validation.npy").exists():
                vc = WindowDataset(p.store, "validation", default_domain=0)
                vidx = make_val_indices(vc.domain, args.val_batches * args.batch, seed=args.seed)
                val_l = DataLoader(Subset(vc, vidx), batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=True)

        target_n = args.max_species if args.max_species > 0 else max_panel_n
        fps_gpu = None
        if target_n > 0 and n_sp > target_n and args.fps_table_size > 0:
            fps_np = build_fps_table(n_sp, target_n, pw_np, table_size=args.fps_table_size, seed=12345 + p_idx * 100 + rank)
            fps_gpu = torch.from_numpy(fps_np).to(device)

        panel_states.append(
            PanelState(
                panel=p,
                n_species=n_sp,
                total_windows=total_w,
                dual_stream=dual,
                n_cne=n_cne,
                n_exon=n_exon,
                pairwise=torch.from_numpy(pw_np).to(device),
                species_stats=st_gpu,
                fps_table_gpu=fps_gpu,
                cne_sampler=cne_s,
                cne_loader=cne_l,
                cne_it=iter(cne_l),
                exon_sampler=exon_s,
                exon_loader=exon_l,
                exon_it=iter(exon_l) if exon_l is not None else None,
                val_loader=val_l,
            )
        )

    fixed_n = args.max_species if args.max_species > 0 else max_panel_n
    # Recompute fps_table if any panel has n_sp > fixed_n and was built before max_panel_n settled
    for p_idx, ps in enumerate(panel_states):
        if ps.n_species > fixed_n and ps.fps_table_gpu is None and args.fps_table_size > 0:
            fps_np = build_fps_table(ps.n_species, fixed_n, ps.pairwise.cpu().numpy(), table_size=args.fps_table_size, seed=12345 + p_idx * 100 + rank)
            ps.fps_table_gpu = torch.from_numpy(fps_np).to(device)

    lengths = [ps.total_windows for ps in panel_states]
    weights = [ps.panel.weight for ps in panel_states]
    panel_probs = compute_panel_probs(lengths, alpha=args.panel_alpha, weights=weights)
    total_windows = sum(lengths)
    eff_batch = args.batch * args.grad_accum * world_size
    if args.epochs is not None and args.epochs > 0:
        args.steps = max(1, math.ceil(args.epochs * total_windows / eff_batch))
    elif args.steps is not None:
        args.epochs = round(args.steps * eff_batch / max(1, total_windows), 3)
    else:
        args.epochs = 1.0
        args.steps = max(1, math.ceil(args.epochs * total_windows / eff_batch))

    decay_start = max(args.warmup, args.steps - max(1, int(round(args.steps * args.decay_frac))))
    window_len = panel_states[0].cne_loader.dataset.windows.shape[1]

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
        dist_msg = ", ".join(
            f"{ps.panel.name}({ps.n_species}sp,{ps.total_windows:,},{ps.n_exon}e+{ps.n_cne}c):{prob:.3f}"
            for ps, prob in zip(panel_states, panel_probs)
        )
        print(
            f"multi-panel [{dist_msg}] fixed_n={fixed_n} stats_dim={args.stats_dim} "
            f"eff_batch={eff_batch} steps={args.steps} ({args.epochs:.2f} ep) "
            f"sched={args.lr_schedule}(decay_start={decay_start}) dist_scale={dist_scale:.4f}",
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
        fixed_n, window_len, dim=args.dim, heads=args.heads,
        layers=args.layers, ffn=args.ffn,
        stats_dim=args.stats_dim, stats_dropout=args.stats_dropout,
        fix_gap_pos=args.fix_gap_pos,
        multiscale_rope=args.multiscale_rope,
        local_homolog_feats=args.local_homolog_feats,
        col_gate=args.col_gate,
        col_prior=args.col_prior,
        ffn_type=args.ffn_type,
    ).to(device)
    if args.init_from is not None:
        load_state_weights(args.init_from, raw_model)
        if rank == 0:
            print(f"init-from weights: {args.init_from}", flush=True)

    if args.compile:
        torch.set_float32_matmul_precision("high")
        cache_dir = f"/tmp/torchinductor_{os.environ.get('USER', 'gpn')}_r{local_rank}"
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", cache_dir)
        compile_mode = "reduce-overhead" if args.grad_accum <= 1 else "default"
        raw_model._eager_forward_hidden = raw_model.forward_hidden
        raw_model.forward_hidden = torch.compile(raw_model.forward_hidden, mode=compile_mode)

    model = nn.parallel.DistributedDataParallel(raw_model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01, fused=torch.cuda.is_available()
    )

    best_val = float("inf")
    step = 0
    stable_saved = False
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "optimizer" not in ckpt:
            raise ValueError(f"{args.resume} is not a full resumable last.pt checkpoint")
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step = int(ckpt["step"]) + 1
        best_val = float(ckpt.get("best_val", float("inf")))
        cur_map = ckpt.get("panels", {})
        for ps in panel_states:
            if ps.panel.name in cur_map:
                ps.restore_cursor(cur_map[ps.panel.name])
        phase_seed = int(args.seed) + step * 9973 + int(rank)
        torch.manual_seed(phase_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(phase_seed)
        stable_saved = step >= decay_start
        if rank == 0:
            print(f"resumed {args.resume} at step={step} best_val={best_val:.4f}", flush=True)

    panel_rng = np.random.default_rng(args.seed + 777 + rank)
    q_gen = torch.Generator().manual_seed(args.seed + 12345 + rank)
    started = time.time()
    model.train()

    while step < args.steps:
        if rank == 0 and args.lr_schedule == "wsd" and not stable_saved and step == decay_start:
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save(raw_model.state_dict(), args.out / "stable_ckpt.pt")
            stable_saved = True
            print(f"step {step}: saved WSD stable_ckpt.pt before decay", flush=True)

        lr_now = lr_schedule_value(
            step, args.steps, args.lr, args.warmup,
            schedule=args.lr_schedule, decay_frac=args.decay_frac, min_lr_frac=args.min_lr_frac,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        optimizer.zero_grad(set_to_none=True)

        step_loss_t = torch.zeros((), dtype=torch.float32, device=device)
        seen_names: list[str] = []
        for ai in range(args.grad_accum):
            pi = int(panel_rng.choice(len(panel_states), p=panel_probs))
            ps = panel_states[pi]
            seen_names.append(ps.panel.name)
            batch = ps.next_batch()
            tokens = batch["tokens"].to(device, non_blocking=True).long()
            domain = batch["domain"].to(device, non_blocking=True)

            if ps.n_species > fixed_n and ps.fps_table_gpu is not None:
                idx = ps.fps_table_gpu[ps.fps_cursor % ps.fps_table_gpu.shape[0]]
                ps.fps_cursor += 1
                tokens = tokens.index_select(2, idx)
                pw_step = ps.pairwise.index_select(0, idx).index_select(1, idx)
                st_step = ps.species_stats.index_select(0, idx) if ps.species_stats is not None else None
                nb_step = compute_neighbors(pw_step, args.neighbor_k)
            elif ps.n_species < fixed_n:
                tokens, pw_step, st_step = _pad_to_max_species(tokens, ps.pairwise, ps.species_stats, fixed_n)
                nb_step = compute_neighbors(pw_step, args.neighbor_k, valid_n=ps.n_species)
            else:
                pw_step = ps.pairwise
                st_step = ps.species_stats
                nb_step = compute_neighbors(pw_step, args.neighbor_k)

            use_msa_drop = (
                args.msa_drop_prob > 0.0
                and float(torch.rand((), generator=q_gen).item()) < args.msa_drop_prob
            )
            msa_drop_mask = (
                torch.full((tokens.shape[0],), use_msa_drop, dtype=torch.bool, device=device)
                if args.msa_drop_prob > 0.0
                else None
            )
            use_clean_q = (
                (not use_msa_drop)
                and args.single_query_prob > 0.0
                and float(torch.rand((), generator=q_gen).item()) < args.single_query_prob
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
                    col_weight=args.col_weight, col_exp=args.col_exp,
                    col_floor=args.col_floor, col_cov_k=args.col_cov_k,
                    pairwise=pw_step, deadzone_tau=args.deadzone_tau,
                    span_prob=args.span_prob, span_min=args.span_min, span_max=args.span_max,
                )

            sync_ctx = model.no_sync() if ai < args.grad_accum - 1 else nullcontext()
            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    m = weight > 0
                    logits_m = model(
                        inputs, pw_step, present, dist_scale=dist_scale,
                        species_stats=st_step,
                        mask_key_shield=args.mask_key_shield,
                        deadzone_tau=args.deadzone_tau,
                        msa_drop_mask=msa_drop_mask,
                        mask_sel=m,
                    )
                    dom_m = domain[:, None, None].expand_as(weight)[m]
                loss, _, _ = compute_domain_loss(logits_m, labels[m], weight[m], dom_m, args.balanced_loss)
                (loss / args.grad_accum).backward()
            step_loss_t = step_loss_t + loss.detach() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if rank == 0 and args.val_every > 0 and step > 0 and step % args.val_every == 0:
            vl = evaluate_panels(raw_model, panel_states, dist_scale, fixed_n, device, args)
            if not math.isnan(vl) and vl < best_val:
                best_val = vl
                torch.save(raw_model.state_dict(), args.out / "best.pt")

        if rank == 0 and args.save_every > 0 and step > 0 and step % args.save_every == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save(raw_model.state_dict(), args.out / f"checkpoint-{step}.pt")
            save_last_ckpt(args.out / "last.pt", raw_model, optimizer, step, best_val, panel_states)

        if rank == 0 and step % args.log_every == 0:
            ep_now = (step + 1) * eff_batch / max(1, total_windows)
            print(
                f"step {step} ep {ep_now:.2f} loss {float(step_loss_t.item()):.4f} "
                f"lr {lr_now:.2e} panels={seen_names} {time.time()-started:.0f}s",
                flush=True,
            )
        step += 1

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save(raw_model.state_dict(), args.out / "model.pt")
        save_last_ckpt(args.out / "last.pt", raw_model, optimizer, max(0, step - 1), best_val, panel_states)
        (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
        print(f"saved {args.out / 'model.pt'} (best_val={best_val:.4f})", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

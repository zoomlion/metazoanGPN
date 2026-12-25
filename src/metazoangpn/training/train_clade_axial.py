"""Train the v6 Species-Agnostic Clade-Cross Axial MSA Transformer (CladeAxialMSA).

Key upgrades over v5 ``train_mlm.py``:
  1. **Multi-track balanced streaming** across arbitrary named window stores
     (e.g. ``exon160:0.40``, ``cne160:0.15``, ``theria160:0.10``,
     ``prom5utr:0.20``, ``utr3:0.15``) with per-track validation loss reporting.
  2. **100% clean clade-masked supervision** on ``T`` dynamically sampled
     diverse target species per example (all species in each target's UPGMA
     clade are masked in ``source_ids`` *before* ``SourceLocalEncoder``, while
     all non-target clades remain clean), plus 3–4 bp micro-span masking and
     BERT 90/10 input retention (10% unmasked in ``target_ids`` while still
     blocked in ``source_ids`` and ``ColCrossAttention``).
  3. **All-N native training + random non-target source dropout** (exposing the
     model to sparse, balanced, and heavily skewed clade densities) +
     ``msa_drop_prob`` pure ``N=1`` single-sequence syntax training guided by
     full-MSA evolutionary column weights.
  4. **DDP + bf16 + ``torch.compile`` + WSD/cosine LR + exact resume**.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from metazoangpn.models.axial import DEFAULT_DIST_SCALE, GAP, MASK_ID, VOCAB
from metazoangpn.models.clade_axial import (
    CladeAxialMSA,
    CladeStructure,
    build_clade_structure,
    pack_clade_tensors,
)
from metazoangpn.training.mask import sample_micro_spans
from metazoangpn.training.train_mlm import ResumableDistributedSampler
from metazoangpn.training.train_multi import lr_schedule_value

COMP_LUT = torch.tensor([0, 4, 3, 2, 1, 5], dtype=torch.long)


class SimpleWindowDataset(Dataset):
    """Memory-mapped ``uint8`` window array returning ``(L, N)`` tensors."""

    def __init__(self, store: Path, split: str) -> None:
        self.windows = np.load(str(store / f"{split}.npy"), mmap_mode="r")

    def __len__(self) -> int:
        return int(self.windows.shape[0])

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(np.array(self.windows[idx], dtype=np.uint8, copy=True))


@dataclass
class TrackState:
    name: str
    store: Path
    weight: float
    n_train: int
    sampler: ResumableDistributedSampler
    loader: DataLoader
    it: object
    val_loader: DataLoader | None
    epoch: int = 0
    step_in_epoch: int = 0

    def next_batch(self) -> torch.Tensor:
        try:
            batch = next(self.it)
        except StopIteration:
            self.epoch += 1
            self.step_in_epoch = 0
            self.sampler.set_epoch(self.epoch)
            self.it = iter(self.loader)
            batch = next(self.it)
        self.step_in_epoch += 1
        return batch

    def cursor_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "step_in_epoch": self.step_in_epoch}

    def restore_cursor(self, d: dict[str, int], batch_size: int) -> None:
        self.epoch = int(d.get("epoch", 0))
        self.step_in_epoch = int(d.get("step_in_epoch", 0))
        self.sampler.set_epoch(self.epoch)
        self.sampler.set_start_offset(self.step_in_epoch * batch_size)
        self.it = iter(self.loader)


def parse_tracks(track_args: list[str]) -> list[tuple[str, Path, float]]:
    """Parse ``name:path:weight`` track specs (or ``name:path`` with equal weight)."""
    out: list[tuple[str, Path, float]] = []
    for raw in track_args:
        parts = raw.split(":")
        if len(parts) == 2:
            name, path_s, w = parts[0], parts[1], 1.0
        elif len(parts) == 3:
            name, path_s, w = parts[0], parts[1], float(parts[2])
        else:
            raise ValueError(f"Invalid --track '{raw}'; expected name:path[:weight]")
        p = Path(path_s)
        if not (p / "train.npy").is_file():
            raise FileNotFoundError(f"Track '{name}' missing train.npy at {p}")
        out.append((name, p, float(w)))
    tot = sum(w for _, _, w in out)
    if tot <= 0:
        raise ValueError("Sum of track weights must be positive")
    return [(n, p, w / tot) for n, p, w in out]


# ---------------------------------------------------------------- clade-masked batch builder


def sample_target_species_per_clade(
    tokens: torch.Tensor,          # (B, L, N)
    clade_id: torch.Tensor,        # (N,) long
    n_clades: int,
    num_targets: int,
) -> torch.Tensor:
    """Sample ``T`` target species per example from distinct present clades on pure GPU.

    Prefers present species so target slots are never wasted on all-gap rows,
    and chooses distinct clades whenever ``n_present_clades >= num_targets`` so
    that every target supervises an independent clade.
    Returns ``target_species: (B, T)`` long tensor in ``[0, N-1]``.
    """
    b, _, n = tokens.shape
    device = tokens.device
    t = min(int(num_targets), n)
    present = (tokens != GAP).any(dim=1)  # (B, N)

    # Pick one random present representative per clade (or any member if clade is all-gap)
    # Use Gumbel-like random keys so zero Python loops over B or C are needed.
    rand_sp = torch.rand((b, n), device=device) + present.float() * 2.0  # present in [2,3), absent in [0,1)
    # Build (B, C, N) masked score to pick best species per clade
    c_mask = F.one_hot(clade_id, num_classes=n_clades).T.bool()  # (C, N)
    sp_scores = rand_sp[:, None, :].masked_fill(~c_mask[None, :, :], -1.0)  # (B, C, N)
    rep_sp = sp_scores.argmax(dim=-1)  # (B, C): one representative species per clade
    clade_present = present.gather(1, rep_sp)  # (B, C) bool

    # Sample T clades prioritizing present clades (without replacement when C >= T)
    clade_key = torch.rand((b, n_clades), device=device) + clade_present.float() * 2.0
    if n_clades >= t:
        chosen_clades = clade_key.topk(t, dim=1).indices  # (B, T)
        return rep_sp.gather(1, chosen_clades)  # (B, T)

    # Rare case C < T (e.g. tiny N): fill remaining slots from remaining present species
    sp_key = torch.rand((b, n), device=device) + present.float() * 2.0
    return sp_key.topk(t, dim=1).indices  # (B, T)


def make_clade_mlm_batch(
    tokens: torch.Tensor,          # (B, L, N) long on device
    clade_id: torch.Tensor,        # (N,) long
    clade_onehot: torch.Tensor,    # (N, C) float32
    *,
    num_targets: int = 12,
    mlm_prob: float = 0.15,
    span_prob: float = 0.012,
    span_min: int = 3,
    span_max: int = 4,
    keep_unmasked_prob: float = 0.10,
    source_drop_prob: float = 0.0,
    source_drop_max_frac: float = 0.35,
    col_weight: bool = True,
    col_exp: float = 1.0,
    col_floor: float = 0.5,
    col_cov_k: float = 4.0,
    mask_sources: bool = False,
) -> dict[str, torch.Tensor]:
    """Build a 100% zero-leak clade-masked training batch for ``CladeAxialMSA``.

    When ``mask_sources=False`` (used with ``own_clade_mask_mode="all_pos"``),
    every target is strictly blocked from reading its own clade across all 128
    positions, so ``source_ids`` stays 100% free of ``MASK_ID`` holes — matching
    single-variant VEP inference where all outgroup clades are 100% unmasked.
    When ``mask_sources=True`` (used with ``masked_pos`` / ``hybrid``), all
    members of each target's clade are replaced with ``MASK_ID`` at masked cols.
    """
    b, l, n = tokens.shape
    c = clade_onehot.shape[1]
    device = tokens.device

    target_species = sample_target_species_per_clade(tokens, clade_id, c, num_targets)  # (B, T)
    t = target_species.shape[1]
    tgt_idx_exp = target_species[:, None, :].expand(b, l, t)
    raw_targets = tokens.gather(2, tgt_idx_exp)  # (B, L, T)
    tgt_valid = raw_targets != GAP  # (B, L, T)

    # Independent per-(b, l, t) token masking + optional 3-4 bp contiguous micro-spans
    # Note: micro-spans are sampled per (b, t) independently along L so targets retain distinct masks
    base_mask = (torch.rand((b, l, t), device=device) < float(mlm_prob)) & tgt_valid
    if span_prob > 0.0:
        # Sample contiguous spans per (B*T, L)
        valid_bt = tgt_valid.permute(0, 2, 1).reshape(b * t, l)
        span_bt = sample_micro_spans(valid_bt, span_prob, span_min=span_min, span_max=span_max)
        base_mask |= span_bt.view(b, t, l).permute(0, 2, 1) & tgt_valid

    # Also occasionally mask full alignment columns across all T targets (~1.5% prob) for global consistency
    # Guarantee at least one masked token per example so loss is always well-defined
    empty = ~base_mask.any(dim=(1, 2))
    if empty.any():
        flat_v = tgt_valid.reshape(b, -1)
        flat_m = base_mask.reshape(b, -1)
        for row in torch.nonzero(empty, as_tuple=False).flatten().tolist():
            nz = torch.nonzero(flat_v[row], as_tuple=False).flatten()
            if nz.numel() > 0:
                flat_m[row, nz[0]] = True

    # Target inputs (BERT 90% [MASK], 10% keep original)
    if keep_unmasked_prob > 0.0:
        replace_mask = base_mask & (torch.rand((b, l, t), device=device) >= float(keep_unmasked_prob))
    else:
        replace_mask = base_mask
    target_ids = raw_targets.clone()
    target_ids[replace_mask] = MASK_ID

    labels = raw_targets.clone()
    labels[~base_mask] = -100

    source_ids = tokens.clone()
    if mask_sources:
        target_clades = clade_id[target_species]  # (B, T)
        tc_exp = target_clades[:, None, :].expand(b, l, t)
        clade_masked_cnt = torch.zeros((b, l, c), dtype=torch.int32, device=device)
        clade_masked_cnt.scatter_add_(2, tc_exp, base_mask.to(torch.int32))
        clade_masked = clade_masked_cnt > 0  # (B, L, C)
        src_masked = clade_masked[:, :, clade_id] & (tokens != GAP)  # (B, L, N)
        source_ids[src_masked] = MASK_ID

    # Optional non-target source species dropout (simulates variable/sparse/skewed trees at inference)
    if source_drop_prob > 0.0 and source_drop_max_frac > 0.0:
        do_drop = (torch.rand((b, 1), device=device) < float(source_drop_prob))  # (B, 1)
        drop_rate = torch.rand((b, 1), device=device) * float(source_drop_max_frac)
        sp_drop = do_drop & (torch.rand((b, n), device=device) < drop_rate)  # (B, N)
        # Never drop the target species themselves (their clade is already handled cleanly)
        tgt_oh = torch.zeros((b, n), dtype=torch.bool, device=device)
        tgt_oh.scatter_(1, target_species, True)
        sp_drop = sp_drop & (~tgt_oh)
        source_ids = source_ids.masked_fill(sp_drop[:, None, :], GAP)

    # Gentle conservation weighting computed strictly on unmasked full-MSA `tokens`
    w_tok = base_mask.float()  # (B, L, T)
    if col_weight:
        counts = torch.stack([(tokens == base_i).float().sum(dim=2) for base_i in range(1, 5)], dim=-1)
        n_base = counts.sum(dim=-1)  # (B, L)
        p = counts / n_base.clamp(min=1.0).unsqueeze(-1)
        entropy = -(p.clamp(min=1e-9).log() * p).sum(dim=-1) / math.log(4.0)
        conf = n_base / (n_base + float(col_cov_k))
        w_col = float(col_floor) + (1.0 - entropy).clamp(min=0.0).pow(float(col_exp)) * conf
        w_tok = w_tok * w_col[:, :, None]

    # Normalize per-example target count so every example contributes equally
    t_present = tgt_valid.any(dim=1).float().sum(dim=1).clamp(min=1.0)  # (B,)
    w_tok = w_tok / t_present[:, None, None]

    return {
        "target_ids": target_ids,
        "source_ids": source_ids,
        "target_species": target_species,
        "target_mask_pos": base_mask,
        "labels": labels,
        "weight": w_tok,
    }


# ---------------------------------------------------------------- evaluation


@torch.no_grad()
def evaluate_tracks(
    model: nn.Module,
    tracks: list[TrackState],
    ct: dict[str, torch.Tensor],
    stats_gpu: torch.Tensor | None,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    was_training = model.training
    model.eval()
    target = getattr(model, "module", model)
    eager_fh = getattr(target, "_eager_forward_hidden", None)
    compiled_fh = target.forward_hidden if eager_fh is not None else None
    if eager_fh is not None:
        target.forward_hidden = eager_fh

    rng_devices = [device] if device.type == "cuda" else []
    per_track: dict[str, float] = {}
    weighted_sum = 0.0
    weight_tot = 0.0
    try:
        for tr in tracks:
            if tr.val_loader is None:
                continue
            loss_sum = w_sum = 0.0
            with torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(0)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(0)
                for i, tok_u8 in enumerate(tr.val_loader):
                    if i >= args.val_batches:
                        break
                    tokens = tok_u8.to(device, non_blocking=True).long()
                    mb = make_clade_mlm_batch(
                        tokens,
                        ct["clade_id"],
                        ct["clade_onehot"],
                        num_targets=args.num_targets,
                        mlm_prob=args.mlm_prob,
                        span_prob=0.0,
                        keep_unmasked_prob=0.0,
                        source_drop_prob=0.0,
                        col_weight=args.col_weight,
                        col_exp=args.col_exp,
                        col_floor=args.col_floor,
                        col_cov_k=args.col_cov_k,
                        mask_sources=(args.own_clade_mask_mode != "all_pos"),
                    )
                    m = mb["weight"] > 0
                    tgt_st = stats_gpu[mb["target_species"]] if stats_gpu is not None else None
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logits_m = model(
                            mb["target_ids"],
                            mb["source_ids"],
                            mb["target_species"],
                            ct["clade_id"],
                            ct["clade_onehot"],
                            ct["in_clade_dist"],
                            ct["clade_dist"],
                            in_clade_min_dist=ct["in_clade_min_dist"],
                            target_mask_pos=mb["target_mask_pos"],
                            target_stats=tgt_st,
                            dist_scale=args.dist_scale,
                            mask_sel=m,
                        )
                    lu = F.cross_entropy(logits_m.float(), mb["labels"][m], reduction="none", ignore_index=-100)
                    wm = mb["weight"][m].float()
                    loss_sum += float((lu * wm).sum().item())
                    w_sum += float(wm.sum().item())
            if dist.is_initialized():
                buf = torch.tensor([loss_sum, w_sum], dtype=torch.float64, device=device)
                dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                loss_sum, w_sum = float(buf[0].item()), float(buf[1].item())
            val_t = loss_sum / max(w_sum, 1e-8)
            per_track[tr.name] = val_t
            weighted_sum += tr.weight * val_t
            weight_tot += tr.weight
    finally:
        if compiled_fh is not None:
            target.forward_hidden = compiled_fh
        if was_training:
            model.train()
    return weighted_sum / max(weight_tot, 1e-8), per_track


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", action="append", required=True,
                    help="repeatable name:window_dir[:weight], e.g. exon:data-root/windows/Amniota50_exon160:0.40")
    ap.add_argument("--phylo", type=Path, required=True, help="dir with pairwise.npy and optional species_stats.npy")
    ap.add_argument("--out", type=Path, required=True)
    # Architecture (default = lean v6-small 33.96M, <v5 34.7M and 5.9x smaller than GPN-Star-V100)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--cross-heads", type=int, default=None)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=1408)
    ap.add_argument("--d-src", type=int, default=192)
    ap.add_argument("--src-conv-blocks", type=int, default=2)
    ap.add_argument("--tgt-conv-blocks", type=int, default=1)
    ap.add_argument("--pool-heads", type=int, default=4)
    ap.add_argument("--own-clade-mask-mode", choices=("masked_pos", "all_pos", "hybrid"), default="all_pos")
    ap.add_argument("--row-gate", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--value-residual", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--diff-cross", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--clade-thres", type=float, default=0.20)
    ap.add_argument("--clade-auto-ratio", type=float, default=0.20)
    ap.add_argument("--dist-scale", type=float, default=DEFAULT_DIST_SCALE)
    ap.add_argument("--clade-evo-ctx", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--col-prior", type=float, default=0.25)
    ap.add_argument("--evo-ctx-drop-prob", type=float, default=0.20,
                    help="drop 9-dim clade_evo_ctx to uniform prior on this fraction of steps so CrossAttention never slacks")
    ap.add_argument("--no-stats", action="store_true")
    ap.add_argument("--stats-dropout", type=float, default=0.15)
    # Masking & augmentation
    ap.add_argument("--num-targets", type=int, default=8)
    ap.add_argument("--mlm-prob", type=float, default=0.15)
    ap.add_argument("--span-prob", type=float, default=0.012)
    ap.add_argument("--span-min", type=int, default=3)
    ap.add_argument("--span-max", type=int, default=4)
    ap.add_argument("--keep-unmasked-prob", type=float, default=0.10)
    ap.add_argument("--source-drop-prob", type=float, default=0.30)
    ap.add_argument("--source-drop-max-frac", type=float, default=0.35)
    ap.add_argument("--msa-drop-prob", type=float, default=0.10)
    ap.add_argument("--revcomp-prob", type=float, default=0.0,
                    help="on-the-fly random revcomp prob (use 0.5 for single-strand stores, 0.0 for double-strand)")
    # Loss weighting
    ap.add_argument("--col-weight", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--col-exp", type=float, default=1.0)
    ap.add_argument("--col-floor", type=float, default=0.5)
    ap.add_argument("--col-cov-k", type=float, default=4.0)
    # Optimization
    ap.add_argument("--steps", type=int, default=0, help="explicit optimizer steps (overrides --epochs if > 0)")
    ap.add_argument("--epochs", type=float, default=2.0, help="effective epochs over sum of track train windows")
    ap.add_argument("--batch", type=int, default=12, help="per-GPU microbatch size")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--schedule", choices=("cosine", "wsd"), default="cosine")
    ap.add_argument("--decay-frac", type=float, default=0.15)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=4000)
    ap.add_argument("--val-batches", type=int, default=48)
    ap.add_argument("--save-every", type=int, default=8000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # DDP init
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    pw_np = np.load(args.phylo / "pairwise.npy").astype(np.float32)
    cs: CladeStructure = build_clade_structure(
        pw_np, clade_thres=args.clade_thres, auto_ratio=args.clade_auto_ratio,
    )
    ct = pack_clade_tensors(cs, device)

    stats_gpu = None
    stats_dim = 0
    sp_stats_path = args.phylo / "species_stats.npy"
    if not args.no_stats and sp_stats_path.is_file():
        st_np = np.load(sp_stats_path).astype(np.float32)
        stats_dim = int(st_np.shape[1])
        stats_gpu = torch.from_numpy(st_np).to(device)

    track_specs = parse_tracks(args.track)
    tracks: list[TrackState] = []
    tot_train_win = 0
    for ti, (tname, tdir, tw) in enumerate(track_specs):
        ds_tr = SimpleWindowDataset(tdir, "train")
        tot_train_win += len(ds_tr)
        samp = ResumableDistributedSampler(ds_tr, num_replicas=world, rank=rank, shuffle=True, seed=args.seed + ti * 97)
        loader = DataLoader(
            ds_tr, batch_size=args.batch, sampler=samp, num_workers=args.workers,
            pin_memory=(device.type == "cuda"), drop_last=True, persistent_workers=(args.workers > 0),
        )
        val_loader = None
        if (tdir / "validation.npy").is_file():
            ds_va = SimpleWindowDataset(tdir, "validation")
            n_val = min(len(ds_va), args.val_batches * args.batch * world)
            rng_v = np.random.default_rng(args.seed + ti)
            v_idx = rng_v.choice(len(ds_va), size=n_val, replace=False).tolist()
            sub_va = Subset(ds_va, v_idx)
            v_samp = ResumableDistributedSampler(sub_va, num_replicas=world, rank=rank, shuffle=False)
            val_loader = DataLoader(sub_va, batch_size=args.batch, sampler=v_samp, num_workers=2, pin_memory=(device.type == "cuda"))
        tracks.append(
            TrackState(
                name=tname, store=tdir, weight=tw, n_train=len(ds_tr),
                sampler=samp, loader=loader, it=iter(loader), val_loader=val_loader,
            )
        )

    eff_batch = args.batch * args.grad_accum * world
    total_steps = args.steps if args.steps > 0 else max(1, int(round((tot_train_win * args.epochs) / eff_batch)))

    model: nn.Module = CladeAxialMSA(
        dim=args.dim,
        heads=args.heads,
        layers=args.layers,
        ffn=args.ffn,
        cross_heads=args.cross_heads,
        d_src=args.d_src,
        src_conv_blocks=args.src_conv_blocks,
        tgt_conv_blocks=args.tgt_conv_blocks,
        pool_heads=args.pool_heads,
        stats_dim=stats_dim,
        stats_dropout=args.stats_dropout,
        multiscale_rope=True,
        own_clade_mask_mode=args.own_clade_mask_mode,
        clade_evo_ctx=args.clade_evo_ctx,
        col_prior=args.col_prior,
        row_gate=args.row_gate,
        value_residual=args.value_residual,
        diff_cross=args.diff_cross,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    if args.init_from is not None:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        st = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        if any(k.startswith("module.") for k in st):
            st = {k[len("module."):]: v for k, v in st.items()}
        model.load_state_dict(st)

    if args.compile:
        raw_m = model
        raw_m._eager_forward_hidden = raw_m.forward_hidden  # type: ignore[attr-defined]
        raw_m.forward_hidden = torch.compile(raw_m.forward_hidden)  # type: ignore[method-assign]

    if world > 1:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=False)

    # AdamW with decoupled weight decay (no decay on biases & norm params)
    decay_p, nodecay_p = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or pname.endswith(".bias") or "norm" in pname.lower():
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=(device.type == "cuda"),
    )

    start_step = 0
    best_val = float("inf")
    if args.resume is not None and args.resume.is_file():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        target_m = getattr(model, "module", model)
        target_m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck.get("step", 0))
        best_val = float(ck.get("best_val", float("inf")))
        for tr in tracks:
            if tr.name in ck.get("tracks", {}):
                tr.restore_cursor(ck["tracks"][tr.name], args.batch)

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        cfg = {
            "arch": "clade_axial",
            "dim": args.dim,
            "heads": args.heads,
            "cross_heads": getattr(model, "module", model).cross_heads,
            "layers": args.layers,
            "ffn": args.ffn,
            "d_src": args.d_src,
            "src_conv_blocks": args.src_conv_blocks,
            "tgt_conv_blocks": args.tgt_conv_blocks,
            "pool_heads": args.pool_heads,
            "own_clade_mask_mode": args.own_clade_mask_mode,
            "row_gate": args.row_gate,
            "value_residual": args.value_residual,
            "diff_cross": args.diff_cross,
            "clade_thres": args.clade_thres,
            "clade_auto_ratio": args.clade_auto_ratio,
            "n_species": cs.n_species,
            "n_clades": cs.n_clades,
            "eff_clade_thres": cs.eff_thres,
            "dist_scale": args.dist_scale,
            "stats_dim": stats_dim,
            "stats_dropout": args.stats_dropout,
            "multiscale_rope": True,
            "num_targets": args.num_targets,
            "mlm_prob": args.mlm_prob,
            "span_prob": args.span_prob,
            "span_min": args.span_min,
            "span_max": args.span_max,
            "keep_unmasked_prob": args.keep_unmasked_prob,
            "source_drop_prob": args.source_drop_prob,
            "msa_drop_prob": args.msa_drop_prob,
            "clade_evo_ctx": args.clade_evo_ctx,
            "col_prior": args.col_prior,
            "evo_ctx_drop_prob": args.evo_ctx_drop_prob,
            "col_weight": args.col_weight,
            "col_exp": args.col_exp,
            "col_floor": args.col_floor,
            "tracks": [{"name": tr.name, "store": str(tr.store), "weight": round(tr.weight, 4), "train_win": tr.n_train} for tr in tracks],
            "total_train_win": tot_train_win,
            "total_steps": total_steps,
            "eff_batch": eff_batch,
            "params": n_params,
            "lr": args.lr,
            "schedule": args.schedule,
            "warmup": args.warmup,
        }
        (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(
            f"[CladeAxial v6] params={n_params/1e6:.2f}M | N={cs.n_species} -> C={cs.n_clades} (thres={cs.eff_thres:.3f}) | "
            f"T={args.num_targets} | eff_b={eff_batch} | steps={total_steps:,} ({args.epochs} ep over {tot_train_win:,} win) | "
            f"tracks={[(t.name, round(t.weight,2), t.n_train) for t in tracks]}",
            flush=True,
        )

    track_probs = np.array([tr.weight for tr in tracks], dtype=np.float64)
    track_probs /= track_probs.sum()
    rng_pick = np.random.default_rng(args.seed + 10007 * rank)
    comp_gpu = COMP_LUT.to(device)

    model.train()
    t_log = time.time()
    loss_acc = 0.0
    log_steps = 0

    def save_ckpt(path: Path, step_i: int, bval: float, full_state: bool = True) -> None:
        raw_m = getattr(model, "module", model)
        if full_state:
            torch.save(
                {
                    "step": step_i,
                    "best_val": bval,
                    "model": raw_m.state_dict(),
                    "optimizer": opt.state_dict(),
                    "tracks": {tr.name: tr.cursor_dict() for tr in tracks},
                },
                path,
            )
        else:
            torch.save(raw_m.state_dict(), path)

    for step in range(start_step + 1, total_steps + 1):
        lr_cur = lr_schedule_value(
            step, total_steps, args.lr, args.warmup,
            schedule=args.schedule, decay_frac=args.decay_frac, min_lr_frac=args.min_lr_frac,
        )
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(args.grad_accum):
            t_idx = int(rng_pick.choice(len(tracks), p=track_probs))
            tr = tracks[t_idx]
            tokens = tr.next_batch().to(device, non_blocking=True).long()
            if args.revcomp_prob > 0.0:
                rc_m = torch.rand((tokens.shape[0],), device=device) < args.revcomp_prob
                if rc_m.any():
                    tokens[rc_m] = comp_gpu[tokens[rc_m].flip(1)]

            mb = make_clade_mlm_batch(
                tokens,
                ct["clade_id"],
                ct["clade_onehot"],
                num_targets=args.num_targets,
                mlm_prob=args.mlm_prob,
                span_prob=args.span_prob,
                span_min=args.span_min,
                span_max=args.span_max,
                keep_unmasked_prob=args.keep_unmasked_prob,
                source_drop_prob=args.source_drop_prob,
                source_drop_max_frac=args.source_drop_max_frac,
                col_weight=args.col_weight,
                col_exp=args.col_exp,
                col_floor=args.col_floor,
                col_cov_k=args.col_cov_k,
                mask_sources=(args.own_clade_mask_mode != "all_pos"),
            )
            msa_drop = None
            if args.msa_drop_prob > 0.0:
                # Always pass fixed-shape (B,) bool tensor so torch.compile keeps one static graph
                msa_drop = torch.rand((tokens.shape[0],), device=device) < float(args.msa_drop_prob)
            evo_ctx_drop = None
            if args.clade_evo_ctx and args.evo_ctx_drop_prob > 0.0:
                evo_ctx_drop = torch.rand((tokens.shape[0],), device=device) < float(args.evo_ctx_drop_prob)
            m = mb["weight"] > 0
            tgt_st = stats_gpu[mb["target_species"]] if stats_gpu is not None else None

            sync_ctx = model.no_sync() if (world > 1 and micro < args.grad_accum - 1) else nullcontext()
            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits_m = model(
                        mb["target_ids"],
                        mb["source_ids"],
                        mb["target_species"],
                        ct["clade_id"],
                        ct["clade_onehot"],
                        ct["in_clade_dist"],
                        ct["clade_dist"],
                        in_clade_min_dist=ct["in_clade_min_dist"],
                        target_mask_pos=mb["target_mask_pos"],
                        target_stats=tgt_st,
                        msa_drop_mask=msa_drop,
                        evo_ctx_drop_mask=evo_ctx_drop,
                        dist_scale=args.dist_scale,
                        mask_sel=m,
                    )
                lu = F.cross_entropy(logits_m.float(), mb["labels"][m], reduction="none", ignore_index=-100)
                wm = mb["weight"][m].float()
                loss = (lu * wm).sum() / wm.sum().clamp(min=1e-8) + 0.0 * logits_m.float().sum()
                (loss / args.grad_accum).backward()
            step_loss += float(loss.detach().item()) / args.grad_accum

        if args.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        loss_acc += step_loss
        log_steps += 1

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t_log
            if rank == 0:
                avg_l = loss_acc / max(1, log_steps)
                wps = (log_steps * eff_batch) / max(dt, 1e-3)
                print(
                    f"step {step:6d}/{total_steps} | loss={avg_l:.4f} | lr={lr_cur:.2e} | {wps:.1f} win/s",
                    flush=True,
                )
            loss_acc = 0.0
            log_steps = 0
            t_log = time.time()

        if (args.val_every > 0 and step % args.val_every == 0) or step == total_steps:
            val_loss, per_tr = evaluate_tracks(model, tracks, ct, stats_gpu, args, device)
            if rank == 0:
                detail = " ".join(f"{k}={v:.4f}" for k, v in per_tr.items())
                improved = val_loss < best_val
                if improved:
                    best_val = val_loss
                    save_ckpt(args.out / "best.pt", step, best_val, full_state=False)
                print(
                    f"  [VAL step {step}] weighted={val_loss:.4f} (best={best_val:.4f}{' *' if improved else ''}) | {detail}",
                    flush=True,
                )

        if args.save_every > 0 and step % args.save_every == 0 and rank == 0:
            save_ckpt(args.out / f"checkpoint-{step}.pt", step, best_val, full_state=True)
            save_ckpt(args.out / "last.pt", step, best_val, full_state=True)

    if rank == 0:
        save_ckpt(args.out / "model.pt", total_steps, best_val, full_state=False)
        save_ckpt(args.out / "last.pt", total_steps, best_val, full_state=True)
        print(f"DONE training {args.out} | best_val={best_val:.4f}", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

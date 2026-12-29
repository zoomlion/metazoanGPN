"""Train the PhyloAxial v7.1 Species-Agnostic Clade-Cross Axial MSA Transformer.

Key features:
  1. **Multi-track balanced streaming** across arbitrary named window stores
     (e.g. ``exon160:0.54``, ``cne160:0.34``, ``prom5utr:0.06``, ``utr3:0.06``)
     with per-track validation loss reporting.
  2. **Zero-leak clade-blocked supervision** on ``T`` dynamically sampled
     diverse target species per example (``own_clade_mask_mode="all_pos"``
     keeps ``source_ids`` free of ``MASK_ID`` holes, matching VEP inference),
     plus 3–4 bp micro-span masking and BERT 95/5 input retention.
  3. **Tree-depth-adaptive & reference-free**:
       - Ratio-based UPGMA clade partitioning (``--clade-ratio-list``, clamped
         below by ``--clade-thres`` anti-leak floor ``0.05``) with physical
         branch lengths untouched in FIRE & Felsenstein.
       - 8-rate gated zero-mean Felsenstein output residual + startup-calibrated
         outgroup-only ``fels_lrt`` (``phyloP_free``) conservation loss weighting
         preserved on ``msa_drop`` / ``evo_ctx_drop`` rows (zero forward leak).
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
    apply_sister_shield_to_list,
    build_clade_structure,
    build_clade_structures_auto_phys,
    build_clade_structures_by_ratios,
    pack_clade_tensors,
)
from metazoangpn.phylo.felsenstein import DEFAULT_FELS_RATES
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
    col_floor: float = 1.5,
    col_cov_k: float = 4.0,
    mask_sources: bool = False,
    neutral_entropy_min: float = 0.45,
    neutral_min_clades: int = 4,
    neutral_flank_radius: int = 6,
    full_col_blackout_prob: float = 0.0,
    blackout_min: int = 8,
    blackout_max: int = 16,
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

    # Optional v8 full-column motif blackout: on ~full_col_blackout_prob of windows, mask ONE
    # contiguous 8-16 bp block across ALL target AND ALL N source species so same-column copying
    # is physically impossible while ~116 bp of flanking 50-species MSA remains intact.
    full_col_mask = torch.zeros((b, l), dtype=torch.bool, device=device)
    if full_col_blackout_prob > 0.0 and l > max(blackout_min, 2):
        b_lo = max(1, min(int(blackout_min), l - 2))
        b_hi = max(b_lo, min(int(blackout_max), l - 2))
        do_bo = torch.rand((b,), device=device) < float(full_col_blackout_prob)
        bo_rows = torch.nonzero(do_bo, as_tuple=False).flatten().tolist()
        if bo_rows:
            blens = torch.randint(b_lo, b_hi + 1, (len(bo_rows),), device=device).tolist()
            for row, blen in zip(bo_rows, blens):
                st = int(torch.randint(0, l - blen + 1, (1,), device=device).item())
                full_col_mask[row, st : st + blen] = True
        base_mask |= full_col_mask[:, :, None] & tgt_valid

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

    # Preserve un-blacked-out source_ids strictly for no_grad ground-truth fels_lrt / p_slow targets;
    # physically overwrite blacked-out columns with GAP in model-visible source_ids.
    fels_source_ids = source_ids.clone()
    if full_col_mask.any():
        source_ids = source_ids.masked_fill(full_col_mask[:, :, None], GAP)

    # Compute clade-balanced base distribution ONCE for both unbiased outgroup weighting and hollow-flank neutral mask
    oh_f = clade_onehot.to(torch.float32)
    s_obs_full = ((tokens >= 1) & (tokens <= 4)).to(torch.float32)
    c_obs_full = torch.matmul(s_obs_full, oh_f)  # (B, L, C)
    c_has_full = (c_obs_full > 0.0).to(torch.float32)  # (B, L, C)
    c_eff_full = c_has_full.sum(dim=-1)  # (B, L)
    s_oh_full = F.one_hot(tokens.clamp(0, 5), num_classes=6)[..., 1:5].to(torch.float32) * s_obs_full.unsqueeze(-1)
    c_prob_full = torch.matmul(s_oh_full.permute(0, 1, 3, 2), oh_f) / c_obs_full.clamp(min=1.0).unsqueeze(2)  # (B, L, 4, C)
    c_prob_sum = c_prob_full.sum(dim=-1)  # (B, L, 4)

    # Unbiased outgroup-only conservation weighting: strictly excludes each target's own clade
    # so w_col(X_{-clade(t)}) has 0.0 dependence on target label y (zero Bayes-optimal LLR bias!).
    w_tok = base_mask.float()  # (B, L, T)
    if col_weight:
        tc = clade_id[target_species]  # (B, T)
        own_h = c_has_full.gather(2, tc[:, None, :].expand(b, l, t))  # (B, L, T)
        own_p = c_prob_full.gather(3, tc[:, None, None, :].expand(b, l, 4, t)).permute(0, 1, 3, 2)  # (B, L, T, 4)
        out_ceff = (c_eff_full[:, :, None] - own_h).clamp(min=0.0)  # (B, L, T)
        out_p = (c_prob_sum[:, :, None, :] - own_p).clamp(min=0.0) / out_ceff.clamp(min=1.0).unsqueeze(-1)
        ent_out = -(out_p * out_p.clamp(min=1e-9).log()).sum(dim=-1) / math.log(4.0)  # (B, L, T)
        conf_out = out_ceff / (out_ceff + float(col_cov_k))
        w_col = float(col_floor) + (1.0 - ent_out).clamp(min=0.0).pow(float(col_exp)) * conf_out
        w_tok = w_tok * w_col

    # Normalize per-example target count so every example contributes equally
    t_present = tgt_valid.any(dim=1).float().sum(dim=1).clamp(min=1.0)  # (B,)
    w_tok = w_tok / t_present[:, None, None]

    # Putatively neutral column mask using HOLLOW ±r flanking entropy (strictly excluding center col l!).
    # Eliminates center-column CpG ascertainment bias while naturally selecting intronic/flanking neutral regions.
    p_clade = c_prob_sum / c_eff_full.clamp(min=1.0).unsqueeze(-1)  # (B, L, 4)
    ent_clade = -(p_clade * p_clade.clamp(min=1e-9).log()).sum(dim=-1) / math.log(4.0)  # (B, L)
    if int(neutral_flank_radius) > 0:
        r_f = int(neutral_flank_radius)
        win_f = 2 * r_f + 1
        v_col = (c_eff_full >= float(neutral_min_clades)).to(torch.float32)  # (B, L)
        ev = ent_clade * v_col
        f_sum_e = (float(win_f) * F.avg_pool1d(ev.unsqueeze(1), kernel_size=win_f, stride=1, padding=r_f, count_include_pad=True).squeeze(1) - ev).clamp(min=0.0)
        f_sum_v = (float(win_f) * F.avg_pool1d(v_col.unsqueeze(1), kernel_size=win_f, stride=1, padding=r_f, count_include_pad=True).squeeze(1) - v_col).clamp(min=0.0)
        flank_ent = f_sum_e / f_sum_v.clamp(min=1.0)
        col_is_neutral = (flank_ent >= float(neutral_entropy_min)) & (f_sum_v >= float(r_f)) & (c_eff_full >= float(neutral_min_clades))
    else:
        col_is_neutral = (ent_clade >= float(neutral_entropy_min)) & (c_eff_full >= float(neutral_min_clades))
    tgt_is_acgt = (raw_targets >= 1) & (raw_targets <= 4)  # (B, L, T)
    neutral_mask = col_is_neutral[:, :, None] & tgt_is_acgt  # (B, L, T)

    return {
        "target_ids": target_ids,
        "raw_targets": raw_targets,
        "source_ids": source_ids,
        "target_species": target_species,
        "target_mask_pos": base_mask,
        "labels": labels,
        "weight": w_tok,
        "neutral_mask": neutral_mask,
        "full_col_mask": full_col_mask,
        "fels_source_ids": fels_source_ids,
    }


# ---------------------------------------------------------------- evaluation


def compute_fels_lrt_weights(
    fels_lrt: torch.Tensor,                       # (B, L, T) >= 0 outgroup-only LRT
    lrt_scale: float = 30.0,                      # tree-depth-adaptive clade LRT_p99 (>= 2.0)
    drop_mask: torch.Tensor | None = None,        # (B,) bool (optional manual override)
    mode: str = "linear16",                       # "linear16" (canonical best: 0.25x->16.0x) | "log1p5" (ablation: 0.5x->5.0x)
    log1p_k: float = 5.0,                         # saturation curvature for log1p5 ablation
) -> torch.Tensor:
    """Tree-depth-adaptive reference-free GPN-Star-style conservation loss weight.

    Normalizes exact outgroup-only Felsenstein LRT by the clade's own empirical p99
    ``lrt_scale`` (calibrated once at startup in < 1s) while requiring ``LRT >= 1.0``
    so shallow 2-species matches never get falsely amplified.
      - ``linear16`` (canonical default, 64x range): distant neutral 0.25x -> flank 1.00x -> p99 core 16.00x
      - ``log1p5`` (ablation, 10x range): distant neutral 0.50x -> flank 1.00x -> p99 core 5.00x
    """
    b, l, t = fels_lrt.shape
    lrt = fels_lrt.float().clamp(min=0.0)
    scale = max(float(lrt_scale), 2.0)
    # Noise gate suppresses shallow 2-species accidental matches (LRT <= 0.5 -> 0, LRT >= 1.5 -> 1)
    gate = ((lrt - 0.5) / 1.0).clamp(0.0, 1.0)
    lrt_norm = (lrt / scale) * gate
    lrt_sm = F.max_pool1d(
        lrt.permute(0, 2, 1).reshape(b * t, 1, l),
        kernel_size=7, stride=1, padding=3,
    ).view(b, t, l).permute(0, 2, 1)
    flank_thr = max(0.2 * scale, 1.0)
    f_frac = (lrt_sm / flank_thr).clamp(max=1.0)
    if mode == "log1p5":
        k = max(float(log1p_k), 0.1)
        core = (1.0 + 4.0 * torch.log1p(k * lrt_norm) / math.log1p(k)).clamp(max=5.0)
        flank = 0.50 + 0.50 * f_frac
    elif mode == "linear16":
        core = (1.0 + 15.0 * lrt_norm).clamp(max=16.0)
        flank = 0.25 + 0.75 * f_frac
    else:
        raise ValueError(f"Unsupported fels_weight_mode={mode!r}; expected 'log1p5' or 'linear16'")
    w = core * flank
    if drop_mask is not None:
        w = torch.where(drop_mask.bool()[:, None, None], torch.ones_like(w), w)
    return w


@torch.no_grad()
def calibrate_fels_lrt_scale(
    tracks: list[TrackState],
    ct: dict[str, object],
    device: torch.device,
    *,
    num_targets: int = 8,
    n_samples: int = 512,
    seed: int = 0,
    min_scale: float = 2.0,
) -> float:
    """Estimate clade-specific ``LRT_p99`` across observed columns in < 1s at startup.

    Samples proportionally across training tracks (purely no-grad Felsenstein LRT,
    no model forward pass), broadcasts across DDP ranks so every rank matches bit-for-bit.
    """
    from metazoangpn.phylo.felsenstein import felsenstein_for_targets

    phylo_pack = ct.get("phylo_pack")
    if phylo_pack is None or not tracks:
        return 30.0

    rank = dist.get_rank() if dist.is_initialized() else 0
    scale_val = 30.0
    if rank == 0:
        rng = np.random.default_rng(seed + 1337)
        probs = np.array([tr.weight for tr in tracks], dtype=np.float64)
        probs /= max(probs.sum(), 1e-12)
        clade_id = ct["clade_id"]  # type: ignore[assignment]
        c_cnt = int(ct["clade_onehot"].shape[1])  # type: ignore[union-attr]
        k_rates = int(phylo_pack["n_rates"])  # type: ignore[index]
        r_neut_idx = max(0, min(int(phylo_pack.get("r_neut_idx", max(k_rates - 2, 0))), k_rates - 1))  # type: ignore[union-attr]
        vals: list[torch.Tensor] = []
        seen = 0
        chunk = 16
        while seen < n_samples:
            ti = int(rng.choice(len(tracks), p=probs))
            ds = tracks[ti].loader.dataset
            bs = min(chunk, n_samples - seen, len(ds))
            idxs = rng.choice(len(ds), size=bs, replace=False)
            tok = torch.stack([ds[int(i)] for i in idxs], dim=0).to(device=device, dtype=torch.long)
            t_sp = sample_target_species_per_clade(tok, clade_id, c_cnt, min(num_targets, c_cnt))
            logL_t, _, obs_t = felsenstein_for_targets(tok, t_sp, phylo_pack, clade_id=clade_id)  # type: ignore[arg-type]
            site_ll = torch.logsumexp(logL_t, dim=-1) - math.log(4.0)
            lrt = (2.0 * (site_ll[..., : r_neut_idx + 1].amax(dim=-1) - site_ll[..., r_neut_idx])).clamp(min=0.0)
            v = lrt[obs_t]
            if v.numel() > 0:
                vals.append(v.float().cpu())
            seen += bs
        if vals:
            all_v = torch.cat(vals, dim=0)
            if all_v.numel() > 200_000:
                all_v = all_v[torch.randperm(all_v.numel())[:200_000]]
            p99 = float(torch.quantile(all_v, 0.99).item())
            scale_val = max(p99, float(min_scale))
        else:
            scale_val = max(float(min_scale), 2.0)

    if dist.is_initialized():
        buf = torch.tensor([scale_val], dtype=torch.float32, device=device)
        dist.broadcast(buf, src=0)
        scale_val = float(buf.item())
    return scale_val


def _add_neutral_prior(
    logits_m: torch.Tensor,
    n_logits_m: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Add ``scale * stop_grad(centered_log_softmax(neutral[1:5]))`` to ``ACGT`` logits.

    Zero shift relative to GAP/MASK and exact zero gradient from main loss into ``neutral_head``.
    """
    if n_logits_m is None or scale <= 0.0:
        return logits_m.float()
    n_lp = F.log_softmax(n_logits_m[..., 1:5].detach().float(), dim=-1)
    n_centered = n_lp - n_lp.mean(dim=-1, keepdim=True)
    out = logits_m.float().clone()
    out[..., 1:5] = out[..., 1:5] + float(scale) * n_centered
    return out


def _unpack_model_out(
    out: object,
    *,
    return_neutral: bool,
    return_fels_lrt: bool,
    return_pslow_aux: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, torch.Tensor | None] | None]:
    """Unpack ``CladeAxialMSA.forward`` return value into ``(logits, n_logits, fels_lrt, aux_dict)``."""
    aux_dict: dict[str, torch.Tensor | None] | None = None
    if return_pslow_aux:
        if return_neutral and return_fels_lrt:
            logits_m, n_logits, fels_lrt, aux_dict = out  # type: ignore[misc]
            return logits_m, n_logits, fels_lrt, aux_dict
        if return_neutral:
            logits_m, n_logits, aux_dict = out  # type: ignore[misc]
            return logits_m, n_logits, None, aux_dict
        if return_fels_lrt:
            logits_m, fels_lrt, aux_dict = out  # type: ignore[misc]
            return logits_m, None, fels_lrt, aux_dict
        logits_m, aux_dict = out  # type: ignore[misc]
        return logits_m, None, None, aux_dict
    if return_neutral and return_fels_lrt:
        logits_m, n_logits, fels_lrt = out  # type: ignore[misc]
        return logits_m, n_logits, fels_lrt, None
    if return_neutral:
        logits_m, n_logits = out  # type: ignore[misc]
        return logits_m, n_logits, None, None
    if return_fels_lrt:
        logits_m, fels_lrt = out  # type: ignore[misc]
        return logits_m, None, fels_lrt, None
    return out, None, None, None  # type: ignore[return-value]


@torch.no_grad()
def evaluate_tracks(
    model: nn.Module,
    tracks: list[TrackState],
    ct: dict[str, object],
    stats_gpu: torch.Tensor | None,
    args: argparse.Namespace,
    device: torch.device,
    *,
    fels_lrt_scale: float = 30.0,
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
    uw_loss_sum = uw_cnt_sum = 0.0
    mod_loss_sum = mod_cnt_sum = 0.0
    hi_loss_sum = hi_cnt_sum = 0.0
    neut_loss_sum = 0.0
    neut_cnt_sum = 0.0
    w_mode = getattr(args, "fels_weight_mode", "linear16")
    w_k = float(getattr(args, "fels_log1p_k", 5.0))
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
                        col_weight=False,
                        mask_sources=False,
                        neutral_entropy_min=args.neutral_entropy_min,
                        neutral_min_clades=args.neutral_min_clades,
                        neutral_flank_radius=args.neutral_flank_radius,
                    )
                    m = mb["weight"] > 0
                    tgt_st = stats_gpu[mb["target_species"]] if stats_gpu is not None else None
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        out = model(
                            mb["target_ids"],
                            mb["source_ids"],
                            mb["target_species"],
                            ct["clade_id"],
                            ct["clade_onehot"],
                            ct["in_clade_dist"],
                            ct["clade_dist"],
                            in_clade_min_dist=ct["in_clade_min_dist"],
                            phylo_pack=ct.get("phylo_pack"),
                            target_mask_pos=mb["target_mask_pos"],
                            target_stats=tgt_st,
                            dist_scale=args.dist_scale,
                            mask_sel=m,
                            return_neutral=bool(args.neutral_head),
                            return_fels_lrt=bool(args.col_weight),
                            neutral_seq_ids=mb["raw_targets"] if args.neutral_head else None,
                            is_identity_clade=bool(ct.get("is_identity_clade", False)),
                        )
                    logits_m, n_logits, fels_lrt, _ = _unpack_model_out(
                        out,
                        return_neutral=bool(args.neutral_head),
                        return_fels_lrt=bool(args.col_weight),
                    )
                    if n_logits is not None:
                        nm = mb["neutral_mask"]
                        if nm.any():
                            n_lu = F.cross_entropy(n_logits[nm].float(), mb["raw_targets"][nm], reduction="sum")
                            neut_loss_sum += float(n_lu.item())
                            neut_cnt_sum += float(nm.sum().item())
                    logits_eval = (
                        _add_neutral_prior(logits_m, n_logits[m] if n_logits is not None else None, 1.0)
                        if getattr(args, "neutral_prior_decouple", False)
                        else logits_m.float()
                    )
                    lu = F.cross_entropy(logits_eval, mb["labels"][m], reduction="none", ignore_index=-100)
                    w_base = mb["weight"][m].float()
                    wm = w_base
                    if fels_lrt is not None:
                        lrt_m = fels_lrt[m].float()
                        wm = wm * compute_fels_lrt_weights(
                            fels_lrt, lrt_scale=fels_lrt_scale, mode=w_mode, log1p_k=w_k,
                        )[m]
                        mod_sel = (lrt_m >= 1.0) & (lrt_m < 5.0)
                        hi_sel = lrt_m >= 5.0
                        if mod_sel.any():
                            mod_loss_sum += float((lu[mod_sel] * w_base[mod_sel]).sum().item())
                            mod_cnt_sum += float(w_base[mod_sel].sum().item())
                        if hi_sel.any():
                            hi_loss_sum += float((lu[hi_sel] * w_base[hi_sel]).sum().item())
                            hi_cnt_sum += float(w_base[hi_sel].sum().item())
                    uw_loss_sum += float((lu * w_base).sum().item())
                    uw_cnt_sum += float(w_base.sum().item())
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
        if dist.is_initialized():
            sbuf = torch.tensor(
                [uw_loss_sum, uw_cnt_sum, mod_loss_sum, mod_cnt_sum, hi_loss_sum, hi_cnt_sum],
                dtype=torch.float64, device=device,
            )
            dist.all_reduce(sbuf, op=dist.ReduceOp.SUM)
            uw_loss_sum, uw_cnt_sum, mod_loss_sum, mod_cnt_sum, hi_loss_sum, hi_cnt_sum = [float(x) for x in sbuf.tolist()]
        if uw_cnt_sum > 0.0:
            per_track["uw"] = uw_loss_sum / uw_cnt_sum
        if mod_cnt_sum > 0.0:
            per_track["modLRT"] = mod_loss_sum / mod_cnt_sum
        if hi_cnt_sum > 0.0:
            per_track["hiLRT"] = hi_loss_sum / hi_cnt_sum
        if args.neutral_head:
            if dist.is_initialized():
                nbuf = torch.tensor([neut_loss_sum, neut_cnt_sum], dtype=torch.float64, device=device)
                dist.all_reduce(nbuf, op=dist.ReduceOp.SUM)
                neut_loss_sum, neut_cnt_sum = float(nbuf[0].item()), float(nbuf[1].item())
            if neut_cnt_sum > 0.0:
                per_track["neutral7"] = neut_loss_sum / neut_cnt_sum
        if getattr(args, "pslow_aux", False) and getattr(target, "pslow_head", None) is not None:
            # Pure N=1 check: verify DNA -> (p_slow, demeaned Δp_slow) reflects real sequence grammar
            ps_pr, ps_tr, dps_pr, dps_tr = [], [], [], []
            with torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(1234)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(1234)
                for tr in tracks[:2]:
                    if tr.val_loader is None:
                        continue
                    for i, tok_u8 in enumerate(tr.val_loader):
                        if i >= 2:
                            break
                        tokens = tok_u8.to(device, non_blocking=True).long()
                        mb = make_clade_mlm_batch(
                            tokens, ct["clade_id"], ct["clade_onehot"],
                            num_targets=args.num_targets, mlm_prob=args.mlm_prob,
                            span_prob=0.0, keep_unmasked_prob=0.0, source_drop_prob=0.0,
                            col_weight=False, mask_sources=False,
                        )
                        m = mb["weight"] > 0
                        tgt_st = stats_gpu[mb["target_species"]] if stats_gpu is not None else None
                        n1_m = torch.ones((tokens.shape[0],), dtype=torch.bool, device=device)
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            out_p = model(
                                mb["target_ids"], mb["source_ids"], mb["target_species"],
                                ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
                                in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct.get("phylo_pack"),
                                target_mask_pos=mb["target_mask_pos"], target_stats=tgt_st,
                                msa_drop_mask=n1_m, dist_scale=args.dist_scale, mask_sel=m,
                                return_neutral=False, return_fels_lrt=True, return_pslow_aux=True,
                                is_identity_clade=bool(ct.get("is_identity_clade", False)),
                            )
                        _, _, _, aux_p = _unpack_model_out(out_p, return_neutral=False, return_fels_lrt=True, return_pslow_aux=True)
                        if aux_p is not None and aux_p["pslow_true"] is not None and aux_p["pslow_obs"] is not None:
                            pt = aux_p["pslow_true"].float()
                            po = aux_p["pslow_obs"].bool()
                            cnt_w = po.float().sum(dim=1, keepdim=True)
                            pmean = (pt * po.float()).sum(dim=1, keepdim=True) / cnt_w.clamp(min=1.0)
                            dt = pt - pmean
                            sel = po[m]
                            if sel.any():
                                pr = aux_p["pslow_pred"].float()
                                ps_pr.append(torch.sigmoid(pr[:, 0])[sel].cpu())
                                ps_tr.append(pt[m][sel].cpu())
                            sel_d = (po & (cnt_w >= 16.0))[m]
                            if sel_d.any():
                                pr = aux_p["pslow_pred"].float()
                                dps_pr.append(pr[:, 1][sel_d].cpu())
                                dps_tr.append(dt[m][sel_d].cpu())
            if ps_pr and int(sum(x.numel() for x in ps_pr)) >= 16:
                a_p = torch.cat(ps_pr); a_t = torch.cat(ps_tr)
                if float(a_p.std()) > 1e-6 and float(a_t.std()) > 1e-6:
                    per_track["pslow_n1_r"] = float(torch.corrcoef(torch.stack([a_p, a_t]))[0, 1].item())
            if dps_pr and int(sum(x.numel() for x in dps_pr)) >= 16:
                d_p = torch.cat(dps_pr); d_t = torch.cat(dps_tr)
                if float(d_p.std()) > 1e-6 and float(d_t.std()) > 1e-6:
                    per_track["dpslow_n1_r"] = float(torch.corrcoef(torch.stack([d_p, d_t]))[0, 1].item())
    finally:
        if compiled_fh is not None:
            target.forward_hidden = compiled_fh
        if was_training:
            model.train()
    return weighted_sum / max(weight_tot, 1e-8), per_track


# ---------------------------------------------------------------- main


def verify_species_column_order(
    tracks: list[TrackState],
    pw_np: np.ndarray,
    sp_names: list[str] | None,
    *,
    n_samples: int = 512,
    min_shared_bp: int = 500,
    min_global_r: float = 0.70,
    max_col0_jump: float = 0.20,
    anti_leak_max_pid: float = 0.95,
    min_dead_cov: float = 0.05,
) -> dict[str, object]:
    """Fail fast if window ``.npy`` species columns disagree with ``pairwise.npy``.

    In the same single disk pass (< 0.5 s), also:
      1) flags near-empty dead species rows (``cov < min_dead_cov``), and
      2) calibrates the universal sequence-identity ``shield_adj`` graph
         (all pairs with ``emp_pid >= anti_leak_max_pid`` and ``shared_bp >= min_shared_bp``)
         so ``apply_sister_shield_to_list`` blocks twin-species leaks identically
         across all kingdoms without clade-specific ``min_thres`` magic numbers.
    """
    n_sp = int(pw_np.shape[0])
    shield_adj = np.zeros((n_sp, n_sp), dtype=bool)
    info: dict[str, object] = {"checked": True, "shield_adj": shield_adj, "dead_species": [], "anti_leak_pairs": 0}
    # 1. Exact string-order check whenever species_order.txt is present
    if sp_names is not None:
        for t in tracks:
            ord_p = t.store / "species_order.txt"
            if ord_p.is_file():
                ord_sps = [l.strip() for l in ord_p.read_text().splitlines() if l.strip()]
                if ord_sps != sp_names:
                    raise RuntimeError(
                        f"Species column order mismatch in track {t.name!r}: "
                        f"{ord_p} ({ord_sps[:3]}...) != phylo/species.txt ({sp_names[:3]}...)"
                    )

    # 2. Empirical divergence vs pairwise.npy sanity check (catches legacy stores too)
    if n_sp < 4 or not tracks:
        info["skipped"] = "n_sp<4"
        return info
    chosen = next((t for t in tracks if "exon" in t.name.lower()), None)
    is_cne_only = chosen is None
    if chosen is None:
        chosen = tracks[0]
    arr = np.load(str(chosen.store / "train.npy"), mmap_mode="r")
    if arr.shape[2] != n_sp:
        raise RuntimeError(
            f"Species count mismatch in track {chosen.name!r}: "
            f"train.npy has N={arr.shape[2]}, pairwise.npy has N={n_sp}"
        )
    if len(arr) < 16:
        info["skipped"] = "few_windows"
        return info

    idx = np.linspace(0, len(arr) - 1, num=min(n_samples, len(arr)), dtype=np.int64)
    sub = np.array(arr[idx])
    acgt = (sub >= 1) & (sub <= 4)
    cov_sp = acgt.mean(axis=(0, 1))
    dead_species = [
        (i, sp_names[i] if (sp_names and i < len(sp_names)) else str(i), round(float(cov_sp[i]), 4))
        for i in range(n_sp) if float(cov_sp[i]) < min_dead_cov
    ]
    info["dead_species"] = dead_species

    emp = np.full((n_sp, n_sp), np.nan, dtype=np.float64)
    leaks: list[tuple[int, int, float, float, int]] = []
    n_shield = 0
    for i in range(n_sp):
        for j in range(i + 1, n_sp):
            both = acgt[:, :, i] & acgt[:, :, j]
            nb = int(both.sum())
            if nb >= min_shared_bp:
                pid = float((sub[:, :, i][both] == sub[:, :, j][both]).mean())
                d = 1.0 - pid
                emp[i, j] = emp[j, i] = d
                if (not is_cne_only) and d < 0.08 and float(pw_np[i, j]) > 0.25:
                    leaks.append((i, j, round(d, 4), round(float(pw_np[i, j]), 4), nb))
                if (not is_cne_only) and anti_leak_max_pid > 0.0 and pid >= anti_leak_max_pid:
                    shield_adj[i, j] = shield_adj[j, i] = True
                    n_shield += 1
    info["anti_leak_pairs"] = n_shield

    tri = np.triu(np.ones((n_sp, n_sp), dtype=bool), 1)
    m = np.isfinite(emp) & tri
    if int(m.sum()) < 10:
        info["skipped"] = "few_valid_pairs"
        return info

    r_global = float(np.corrcoef(emp[m], pw_np[m])[0, 1])
    min_r = 0.55 if is_cne_only else min_global_r

    col0_jump = 0.0
    col0_best = 0
    col0_r = float("nan")
    ok0 = np.isfinite(emp[0]).copy()
    ok0[0] = False
    if int(ok0.sum()) >= 5:
        col0_r = float(np.corrcoef(emp[0, ok0], pw_np[0, ok0])[0, 1])
        best_r = col0_r
        for j in range(1, n_sp):
            okj = ok0.copy()
            okj[j] = False
            if int(okj.sum()) >= 5:
                rj = float(np.corrcoef(emp[0, okj], pw_np[j, okj])[0, 1])
                if rj > best_r:
                    best_r, col0_best = rj, j
        col0_jump = best_r - col0_r

    info.update({
        "track": chosen.name,
        "r_emp_pw": round(r_global, 4),
        "col0_r": round(col0_r, 4) if np.isfinite(col0_r) else None,
        "col0_best": int(col0_best),
        "col0_jump": round(col0_jump, 4),
        "n_twin_leaks": len(leaks),
    })

    errs: list[str] = []
    if r_global < min_r:
        errs.append(f"r(emp, pw)={r_global:.4f} < {min_r:.2f}")
    if np.isfinite(col0_r) and col0_jump > max_col0_jump:
        lbl_best = sp_names[col0_best] if (sp_names and col0_best < len(sp_names)) else str(col0_best)
        errs.append(
            f"col 0 matches species[{col0_best}] ({lbl_best}) much better than species[0] "
            f"(r={col0_r:+.3f} -> {col0_r + col0_jump:+.3f}, jump={col0_jump:+.3f} > {max_col0_jump:.2f})"
        )
    if leaks:
        errs.append(f"{len(leaks)} severe twin-species leak pair(s) (emp<0.08 & pw>0.25): {leaks[:3]}")
    if errs:
        raise RuntimeError(
            f"Species column-order pre-flight check FAILED on track {chosen.name!r}: "
            + "; ".join(errs)
            + ". Reorder species.txt / pairwise.npy / species_stats.npy to match train.npy (anchor at col 0)."
        )
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", action="append", required=True,
                    help="repeatable name:window_dir[:weight], e.g. exon:data-root/windows/Amniota50_exon160:0.40")
    ap.add_argument("--phylo", type=Path, required=True, help="dir with pairwise.npy and optional species_stats.npy")
    ap.add_argument("--out", type=Path, required=True)
    # Core architecture (all winning PhyloAxial mechanisms baked in as defaults; ~34.33M params)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--cross-heads", type=int, default=None)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=1408)
    ap.add_argument("--d-src", type=int, default=192)
    ap.add_argument("--src-conv-blocks", type=int, default=1)
    ap.add_argument("--tgt-conv-blocks", type=int, default=1)
    ap.add_argument("--clade-row-layers", type=int, default=2,
                    help="O(C) ungapped per-clade full-sequence RowAttention blocks for intra-clade co-evolution")
    ap.add_argument("--pool-heads", type=int, default=4)
    ap.add_argument("--clade-thres", type=float, default=0.05)
    ap.add_argument("--anti-leak-max-pid", type=float, default=0.95,
                    help="universal empirical exon-identity shield: merge any pair with emp_pid >= this into same clade (0 disables)")
    ap.add_argument("--anti-leak-min-bp", type=int, default=500)
    ap.add_argument("--clade-mode", choices=("auto_phys", "ratio", "fixed"), default="auto_phys",
                    help="auto_phys=log-uniform [h_low, h_high] bounded by min_thres/max_thres/min_clade_frac")
    ap.add_argument("--clade-max-thres", type=float, default=0.28)
    ap.add_argument("--clade-min-clade-frac", type=float, default=0.30)
    ap.add_argument("--clade-n-levels", type=int, default=5)
    ap.add_argument("--clade-ratio-list", default="0.90,0.80,0.68,0.50",
                    help="used when --clade-mode ratio")
    ap.add_argument("--clade-auto-ratio", type=float, default=0.20)
    ap.add_argument("--evo-ctx-version", type=int, default=3,
                    help="3=v7.1/v7.3 (K+7=15 dims); 4=archived v7.2 (K+10=18 dims); 5=v8 (K+3=11 dims, NO log_p4_feat)")
    ap.add_argument("--dist-scale", type=float, default=DEFAULT_DIST_SCALE)
    ap.add_argument("--clade-evo-ctx", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fels-rates", default=",".join(str(r) for r in DEFAULT_FELS_RATES),
                    help="comma-separated K80 rate multiplier grid (default: 8-rate down to 0.001)")
    ap.add_argument("--fels-logit-residual", action=argparse.BooleanOptionalAction, default=True,
                    help="add context-adaptive gated Felsenstein log-odds residual to ACGT output logits")
    ap.add_argument("--neutral-head", action=argparse.BooleanOptionalAction, default=True,
                    help="built-in hollow 7-mer NeutralLocalHead trained on hollow-flank neutral MSA cols")
    ap.add_argument("--neutral-entropy-min", type=float, default=0.45,
                    help="minimum hollow ±flank clade-balanced Shannon entropy to treat col as putatively neutral")
    ap.add_argument("--neutral-min-clades", type=int, default=4,
                    help="minimum observed clades in a column to qualify for NeutralLocalHead supervision")
    ap.add_argument("--neutral-flank-radius", type=int, default=6,
                    help="hollow flanking radius (bp) for neutral column selection (0=legacy center-col filter)")
    ap.add_argument("--neutral-loss-weight", type=float, default=1.0,
                    help="loss multiplier for disjoint-parameter NeutralLocalHead")
    ap.add_argument("--neutral-prior-decouple", action=argparse.BooleanOptionalAction, default=False,
                    help="v8: add stop_grad(centered neutral log_softmax) to ACGT logits during training so head learns pure selection")
    ap.add_argument("--neutral-prior-warmup", type=int, default=1000,
                    help="linear warmup steps for neutral prior weight (0->1)")
    ap.add_argument("--fels-res-drop-prob", type=float, default=0.0,
                    help="v8: decoupled dropout probability on output β·z_fels residual (m_obs=0; keeps CrossAttn+rate_post ON)")
    ap.add_argument("--pslow-aux", action=argparse.BooleanOptionalAction, default=False,
                    help="v8: training-only linear head predicting (p_slow, demeaned Δp_slow) on N=1 and blackout cols")
    ap.add_argument("--pslow-aux-weight", type=float, default=0.5,
                    help="loss multiplier for DNA -> (p_slow, Δp_slow) auxiliary head")
    ap.add_argument("--evo-ctx-drop-prob", type=float, default=0.12,
                    help="drop clade_evo_ctx AND output Felsenstein residual so CrossAttention never slacks")
    ap.add_argument("--no-stats", action="store_true")
    ap.add_argument("--stats-dropout", type=float, default=0.15)
    # Masking & augmentation
    ap.add_argument("--num-targets", type=int, default=16)
    ap.add_argument("--mlm-prob", type=float, default=0.15)
    ap.add_argument("--span-prob", type=float, default=0.012)
    ap.add_argument("--span-min", type=int, default=3)
    ap.add_argument("--span-max", type=int, default=4)
    ap.add_argument("--keep-unmasked-prob", type=float, default=0.05)
    ap.add_argument("--full-col-blackout-prob", type=float, default=0.0,
                    help="v8: fraction of windows receiving 1 contiguous 8-16 bp full-column all-species blackout")
    ap.add_argument("--blackout-min", type=int, default=8)
    ap.add_argument("--blackout-max", type=int, default=16)
    ap.add_argument("--source-drop-prob", type=float, default=0.15)
    ap.add_argument("--source-drop-max-frac", type=float, default=0.35)
    ap.add_argument("--msa-drop-prob", type=float, default=0.10)
    ap.add_argument("--revcomp-prob", type=float, default=0.0,
                    help="on-the-fly random revcomp prob (use 0.5 for single-strand stores, 0.0 for double-strand)")
    # Loss weighting: exact outgroup-only Felsenstein-LRT phyloP_free
    ap.add_argument("--col-weight", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fels-weight-mode", choices=("linear16", "log1p5"), default="linear16",
                    help="linear16=canonical best default (0.25x->16.0x); log1p5=[ablation] 0.5x->5.0x log1p")
    ap.add_argument("--fels-log1p-k", type=float, default=5.0,
                    help="[ablation] saturation curvature k for --fels-weight-mode log1p5")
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
    ap.add_argument("--skip-species-order-check", action="store_true",
                    help="skip startup species-column-order assertion (synthetic unit tests only)")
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
    fels_rates = tuple(float(x.strip()) for x in args.fels_rates.split(",") if x.strip())
    sp_txt = args.phylo / "species.txt"
    nwk_p = args.phylo / "4d_tree.nwk"
    sp_names = [l.strip() for l in sp_txt.read_text().splitlines() if l.strip()] if sp_txt.is_file() else None
    nwk_arg = nwk_p if (nwk_p.is_file() and sp_names is not None) else None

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

    # Mandatory pre-flight species column-order gate + universal empirical sister-shield calibration (DDP-safe)
    n_sp = int(pw_np.shape[0])
    shield_adj = np.zeros((n_sp, n_sp), dtype=bool)
    dead_species: list[tuple[int, str, float]] = []
    anti_leak_pairs = 0
    if not args.skip_species_order_check:
        check_err: list[str | None] = [None]
        check_meta: list[dict[str, object] | None] = [None]
        if rank == 0:
            try:
                res = verify_species_column_order(
                    tracks, pw_np, sp_names,
                    min_shared_bp=int(args.anti_leak_min_bp),
                    anti_leak_max_pid=float(args.anti_leak_max_pid),
                )
                shield_adj = np.asarray(res.pop("shield_adj"), dtype=bool)
                dead_species = list(res.get("dead_species", []))  # type: ignore[arg-type]
                anti_leak_pairs = int(res.get("anti_leak_pairs", 0))
                check_meta[0] = res
            except Exception as exc:
                check_err[0] = str(exc)
        if world > 1:
            dist.broadcast_object_list(check_err, src=0)
        if check_err[0] is not None:
            raise RuntimeError(check_err[0])
        if world > 1:
            sh_t = torch.from_numpy(shield_adj.astype(np.uint8)).to(device)
            dist.broadcast(sh_t, src=0)
            shield_adj = sh_t.cpu().numpy().astype(bool)
            anti_leak_pairs = int(np.triu(shield_adj, 1).sum())
        if rank == 0 and check_meta[0] is not None:
            print(f"[pre-flight] species order OK: {check_meta[0]}", flush=True)
            if dead_species:
                print(f"[WARNING] dead/near-empty species (cov<0.05): {dead_species}", flush=True)

    # Pre-pack unique clade structures (startup < 0.2s)
    if args.clade_mode == "auto_phys":
        ratio_vals = ()
        cs_list, cs_probs_list = build_clade_structures_auto_phys(
            pw_np,
            min_thres=float(args.clade_thres),
            max_thres=float(args.clade_max_thres),
            min_clade_frac=float(args.clade_min_clade_frac),
            n_levels=int(args.clade_n_levels),
            return_weights=True,
        )
        cs_probs = np.asarray(cs_probs_list, dtype=np.float64)
        cs_probs /= cs_probs.sum()
    elif args.clade_mode == "ratio" and args.clade_ratio_list.strip():
        ratio_vals = tuple(float(x.strip()) for x in args.clade_ratio_list.split(",") if x.strip())
        cs_list = build_clade_structures_by_ratios(
            pw_np, ratios=ratio_vals, min_thres=float(args.clade_thres), min_clades=4,
        )
        cs_probs = np.full(len(cs_list), 1.0 / len(cs_list), dtype=np.float64)
    else:
        ratio_vals = ()
        cs_list = [build_clade_structure(pw_np, clade_thres=float(args.clade_thres), auto_ratio=args.clade_auto_ratio)]
        cs_probs = np.array([1.0], dtype=np.float64)
    if float(args.anti_leak_max_pid) > 0.0 and shield_adj.any():
        cs_sh, probs_sh = apply_sister_shield_to_list(cs_list, cs_probs, pw_np, shield_adj)
        if all(c_i.n_clades >= 2 for c_i in cs_sh):
            cs_list, cs_probs = cs_sh, probs_sh
        elif rank == 0:
            print("[WARNING] sister shield skipped: would collapse clade count < 2", flush=True)
    if rank == 0:
        tiers = [(round(c_i.eff_thres, 3), c_i.n_clades, round(float(w_i), 3)) for c_i, w_i in zip(cs_list, cs_probs)]
        print(f"[pre-flight] shielded clades (anti_leak_max_pid={args.anti_leak_max_pid}, pairs={anti_leak_pairs}): {tiers}", flush=True)
    ct_list: list[dict[str, object]] = [
        pack_clade_tensors(
            cs_i, device,
            tree_nwk_path=nwk_arg,
            species_names=sp_names,
            pairwise=pw_np,
            dist_scale=args.dist_scale,
            fels_rates=fels_rates,
        )
        for cs_i in cs_list
    ]
    # Primary clade structure (used for fixed comparable validation & config metadata)
    cs = cs_list[0]
    ct = ct_list[0]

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
        clade_row_layers=args.clade_row_layers,
        pool_heads=args.pool_heads,
        stats_dim=stats_dim,
        stats_dropout=args.stats_dropout,
        multiscale_rope=True,
        own_clade_mask_mode="all_pos",
        clade_evo_ctx=args.clade_evo_ctx,
        evo_ctx_version=int(args.evo_ctx_version),
        fels_n_rates=len(fels_rates),
        fels_logit_residual=args.fels_logit_residual,
        col_prior=0.10,
        fire_mode="log",
        use_target_gap_proj=False,
        neutral_head=args.neutral_head,
        neutral_window_comp=True,
        row_gate=True,
        value_residual=True,
        diff_cross=True,
        pslow_aux=bool(args.pslow_aux),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    if args.init_from is not None:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        st = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        if any(k.startswith("module.") for k in st):
            st = {k[len("module."):]: v for k, v in st.items()}
        model.load_state_dict(st)

    if args.compile:
        if len(ct_list) > 1:
            torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 2 * len(ct_list) + 8)
            # PyTorch 2.6 DDPOptimizer crashes on SymInt outputs across subgraph splits
            # when clade dimension C varies across steps (AttributeError: 'int' has no 'meta').
            torch._dynamo.config.optimize_ddp = False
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
    resumed_lrt_scale: float | None = None
    if args.resume is not None and args.resume.is_file():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        target_m = getattr(model, "module", model)
        target_m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck.get("step", 0))
        best_val = float(ck.get("best_val", float("inf")))
        if "fels_lrt_scale" in ck:
            resumed_lrt_scale = float(ck["fels_lrt_scale"])
        for tr in tracks:
            if tr.name in ck.get("tracks", {}):
                tr.restore_cursor(ck["tracks"][tr.name], args.batch)

    if args.col_weight:
        if resumed_lrt_scale is not None:
            fels_lrt_scale = resumed_lrt_scale
        else:
            fels_lrt_scale = calibrate_fels_lrt_scale(
                tracks, ct, device, num_targets=args.num_targets, n_samples=512, seed=args.seed,
            )
    else:
        fels_lrt_scale = 30.0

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
            "clade_row_layers": args.clade_row_layers,
            "pool_heads": args.pool_heads,
            "own_clade_mask_mode": "all_pos",
            "row_gate": True,
            "value_residual": True,
            "diff_cross": True,
            "clade_mode": args.clade_mode,
            "clade_thres": args.clade_thres,
            "clade_max_thres": args.clade_max_thres,
            "clade_min_clade_frac": args.clade_min_clade_frac,
            "clade_n_levels": args.clade_n_levels,
            "anti_leak_max_pid": float(args.anti_leak_max_pid),
            "anti_leak_pairs": anti_leak_pairs,
            "dead_species": dead_species,
            "clade_ratio_list": list(ratio_vals),
            "clade_auto_ratio": args.clade_auto_ratio,
            "fels_lrt_scale": round(fels_lrt_scale, 4),
            "n_species": cs.n_species,
            "n_clades": cs.n_clades,
            "n_clades_list": [c_i.n_clades for c_i in cs_list],
            "eff_clade_thres": cs.eff_thres,
            "eff_clade_thres_list": [round(c_i.eff_thres, 4) for c_i in cs_list],
            "clade_level_weights": [round(float(x), 4) for x in cs_probs.tolist()],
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
            "evo_ctx_version": int(args.evo_ctx_version),
            "fels_rates": list(fels_rates),
            "fels_logit_residual": args.fels_logit_residual,
            "fire_mode": "log",
            "use_target_gap_proj": False,
            "neutral_head": args.neutral_head,
            "neutral_window_comp": True,
            "neutral_prior_decouple": bool(args.neutral_prior_decouple),
            "neutral_prior_warmup": int(args.neutral_prior_warmup),
            "fels_res_drop_prob": float(args.fels_res_drop_prob),
            "pslow_aux": bool(args.pslow_aux),
            "pslow_aux_weight": float(args.pslow_aux_weight),
            "full_col_blackout_prob": float(args.full_col_blackout_prob),
            "blackout_min": int(args.blackout_min),
            "blackout_max": int(args.blackout_max),
            "neutral_entropy_min": args.neutral_entropy_min,
            "neutral_min_clades": args.neutral_min_clades,
            "neutral_flank_radius": args.neutral_flank_radius,
            "col_prior": 0.10,
            "evo_ctx_drop_prob": args.evo_ctx_drop_prob,
            "col_weight": args.col_weight,
            "col_weight_mode": "fels_lrt" if args.col_weight else "none",
            "fels_weight_mode": args.fels_weight_mode,
            "fels_log1p_k": float(args.fels_log1p_k),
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
        h_tree = len(ct["phylo_pack"]["levels"]) if "phylo_pack" in ct else 0
        print(
            f"[PhyloAxial] params={n_params/1e6:.2f}M | N={cs.n_species} -> C={[(round(x.eff_thres,3), x.n_clades, round(float(w),2)) for x, w in zip(cs_list, cs_probs)]} (H_tree={h_tree}) | "
            f"fels_K={len(fels_rates)} fels_res={args.fels_logit_residual} col_w={'fels_lrt:' + args.fels_weight_mode if args.col_weight else 'none'}"
            f"(p99={fels_lrt_scale:.2f},k={args.fels_log1p_k:.1f}) "
            f"clade_row={args.clade_row_layers} neut={args.neutral_head} | "
            f"T={args.num_targets} | eff_b={eff_batch} | steps={total_steps:,} ({args.epochs} ep over {tot_train_win:,} win) | "
            f"tracks={[(t.name, round(t.weight,2), t.n_train) for t in tracks]}",
            flush=True,
        )

    track_probs = np.array([tr.weight for tr in tracks], dtype=np.float64)
    track_probs /= track_probs.sum()
    rng_pick = np.random.default_rng(args.seed + 10007 * rank)
    # Rank-independent RNG for ct_step so all DDP ranks share the same clade shape per step
    # (prevents staggered torch.compile stalls and singleton-clade zero-grad dilution).
    rng_ct = np.random.default_rng(args.seed + 7919)
    if start_step > 0 and len(ct_list) > 1:
        rng_ct.integers(len(ct_list), size=start_step)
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
                    "fels_lrt_scale": fels_lrt_scale,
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
        ct_step = ct_list[int(rng_ct.choice(len(ct_list), p=cs_probs))] if len(ct_list) > 1 else ct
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
                ct_step["clade_id"],
                ct_step["clade_onehot"],
                num_targets=args.num_targets,
                mlm_prob=args.mlm_prob,
                span_prob=args.span_prob,
                span_min=args.span_min,
                span_max=args.span_max,
                keep_unmasked_prob=args.keep_unmasked_prob,
                source_drop_prob=args.source_drop_prob,
                source_drop_max_frac=args.source_drop_max_frac,
                col_weight=False,
                mask_sources=False,
                neutral_entropy_min=args.neutral_entropy_min,
                neutral_min_clades=args.neutral_min_clades,
                neutral_flank_radius=args.neutral_flank_radius,
                full_col_blackout_prob=args.full_col_blackout_prob,
                blackout_min=args.blackout_min,
                blackout_max=args.blackout_max,
            )
            msa_drop = None
            if args.msa_drop_prob > 0.0:
                # Always pass fixed-shape (B,) bool tensor so torch.compile keeps one static graph
                msa_drop = torch.rand((tokens.shape[0],), device=device) < float(args.msa_drop_prob)
            evo_ctx_drop = None
            if args.clade_evo_ctx and args.evo_ctx_drop_prob > 0.0:
                evo_ctx_drop = torch.rand((tokens.shape[0],), device=device) < float(args.evo_ctx_drop_prob)
            fels_res_drop = None
            if args.fels_logit_residual and args.fels_res_drop_prob > 0.0:
                fels_res_drop = torch.rand((tokens.shape[0],), device=device) < float(args.fels_res_drop_prob)
            m = mb["weight"] > 0
            tgt_st = stats_gpu[mb["target_species"]] if stats_gpu is not None else None
            lam_prior = (
                min(1.0, float(step) / max(1, int(args.neutral_prior_warmup)))
                if (args.neutral_prior_decouple and args.neutral_head)
                else 0.0
            )
            use_pslow_step = bool(args.pslow_aux and args.pslow_aux_weight > 0.0)
            use_bo = bool(args.full_col_blackout_prob > 0.0)

            sync_ctx = model.no_sync() if (world > 1 and micro < args.grad_accum - 1) else nullcontext()
            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(
                        mb["target_ids"],
                        mb["source_ids"],
                        mb["target_species"],
                        ct_step["clade_id"],
                        ct_step["clade_onehot"],
                        ct_step["in_clade_dist"],
                        ct_step["clade_dist"],
                        in_clade_min_dist=ct_step["in_clade_min_dist"],
                        phylo_pack=ct_step.get("phylo_pack"),
                        target_mask_pos=mb["target_mask_pos"],
                        target_stats=tgt_st,
                        msa_drop_mask=msa_drop,
                        evo_ctx_drop_mask=evo_ctx_drop,
                        dist_scale=args.dist_scale,
                        mask_sel=m,
                        return_neutral=bool(args.neutral_head),
                        return_fels_lrt=bool(args.col_weight or use_pslow_step),
                        neutral_seq_ids=mb["raw_targets"] if args.neutral_head else None,
                        is_identity_clade=bool(ct_step.get("is_identity_clade", False)),
                        full_col_mask=mb["full_col_mask"] if use_bo else None,
                        fels_source_ids=mb["fels_source_ids"] if use_bo else None,
                        fels_res_drop_mask=fels_res_drop,
                        return_pslow_aux=use_pslow_step,
                    )
                logits_m, n_logits, fels_lrt, aux_dict = _unpack_model_out(
                    out,
                    return_neutral=bool(args.neutral_head),
                    return_fels_lrt=bool(args.col_weight or use_pslow_step),
                    return_pslow_aux=use_pslow_step,
                )
                logits_train = (
                    _add_neutral_prior(logits_m, n_logits[m] if n_logits is not None else None, lam_prior)
                    if args.neutral_prior_decouple
                    else logits_m.float()
                )
                lu = F.cross_entropy(logits_train, mb["labels"][m], reduction="none", ignore_index=-100)
                wm = mb["weight"][m].float()
                if args.col_weight and fels_lrt is not None:
                    # Preserve full outgroup-only fels_lrt weighting even on msa_drop / blackout / evo_ctx_drop rows
                    # (zero forward leak; prevents 4-5x gradient starvation & gives free MSA->N=1/blackout distillation).
                    wm = wm * compute_fels_lrt_weights(
                        fels_lrt, lrt_scale=fels_lrt_scale,
                        mode=args.fels_weight_mode, log1p_k=args.fels_log1p_k,
                    )[m]
                main_loss = (lu * wm).sum() / wm.sum().clamp(min=1e-8) + 0.0 * logits_m.float().sum()
                loss = main_loss
                if n_logits is not None and args.neutral_loss_weight > 0.0:
                    nm_f = mb["neutral_mask"].float()
                    n_lu = F.cross_entropy(
                        n_logits.reshape(-1, VOCAB).float(),
                        mb["raw_targets"].reshape(-1),
                        reduction="none",
                    ).view_as(nm_f)
                    neut_loss = (n_lu * nm_f).sum() / nm_f.sum().clamp(min=1.0) + 0.0 * n_logits.float().sum()
                    loss = loss + float(args.neutral_loss_weight) * neut_loss
                if aux_dict is not None and aux_dict["pslow_true"] is not None and aux_dict["pslow_obs"] is not None:
                    pr = aux_dict["pslow_pred"].float()
                    pt = aux_dict["pslow_true"].float()
                    po = aux_dict["pslow_obs"].bool()
                    bo_m = mb["full_col_mask"][:, :, None]
                    n1_m = msa_drop[:, None, None] if msa_drop is not None else torch.zeros((tokens.shape[0], 1, 1), dtype=torch.bool, device=device)
                    aux_sel_full = (n1_m | bo_m) & po
                    aux_sel_m = aux_sel_full[m]
                    if aux_sel_m.any():
                        bce_raw = F.binary_cross_entropy_with_logits(pr[:, 0][aux_sel_m], pt[m][aux_sel_m])
                    else:
                        bce_raw = pr[:, 0].sum() * 0.0
                    cnt_w = po.float().sum(dim=1, keepdim=True)
                    pmean = (pt * po.float()).sum(dim=1, keepdim=True) / cnt_w.clamp(min=1.0)
                    dt = pt - pmean
                    aux_d_m = (aux_sel_full & (cnt_w >= 16.0))[m]
                    if aux_d_m.any():
                        sl1_d = F.smooth_l1_loss(pr[:, 1][aux_d_m], dt[m][aux_d_m], beta=0.1)
                    else:
                        sl1_d = pr[:, 1].sum() * 0.0
                    loss = loss + float(args.pslow_aux_weight) * (bce_raw + sl1_d) + 0.0 * pr.sum()
                (loss / args.grad_accum).backward()
            step_loss += float(main_loss.detach().item()) / args.grad_accum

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
            val_loss, per_tr = evaluate_tracks(
                model, tracks, ct, stats_gpu, args, device, fels_lrt_scale=fels_lrt_scale,
            )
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

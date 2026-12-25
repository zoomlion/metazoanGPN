"""Species-Agnostic Clade-Cross Axial MSA Transformer (v6 / CladeAxial).

Designed to overcome the compute, scale, and 2-hop-leakage bottlenecks of
symmetric all-to-all ``AxialMSA`` while strictly improving on GPN-Star:

1. **Zero-Leak Local Source Encoder (``SourceLocalEncoder``)**:
   Unlike GPN-Star's pointwise single-column source lookup, every source
   species first passes through two lightweight gated depthwise-separable 1D
   residual convolutions (``k=7, dil=1`` and ``k=7, dil=2``; ``±10 bp`` local
   receptive field) strictly along sequence axis ``L`` with zero cross-species
   mixing.  Every clade token therefore carries codon/amino-acid phase, local
   TFBS motif context, and indel/alignment-boundary cues at ``O(B·N·L)`` cost.

2. **Adaptive Average-Linkage (UPGMA) Clade Pooling (``CladeAttentionPool``)**:
   Replaces single-linkage connected components (which chain on skewed trees
   and collapse on shallow primate trees) with chaining-free UPGMA clustering
   at ``tau_eff = min(clade_thres, auto_ratio * median_d)``.  Vectorized GPU
   attention pooling collapses any ``N`` (32, 50, 100, 447) into ``C`` balanced
   clade tokens with zero Python loops over clades.

3. **Multi-Target Independent-RoPE Deep Backbone**:
   Training samples ``T`` diverse target species (no reference genome); VEP
   inference runs ``T=1`` (``~15–20x`` faster at ``N=100``, native ``N=447``).
   Each target runs its own ungapped Multi-Scale RoPE ``RowAttention``,
   QK-Norm, per-head physically scale-invariant ``FIRE`` + local-homology
   ``ColCrossAttention`` (``T -> C``), and ``SwiGLU`` FFN.

4. **Position-Selective Own-Clade Masking (0 Leak + Flanking Context)**:
   For any masked target position ``(b, l, t)``, all source species in ``t``'s
   clade are masked with ``MASK_ID`` *before* ``SourceLocalEncoder``, and
   ``ColCrossAttention`` blocks ``t``'s own clade at ``(b, l, t)`` (or at all
   positions when ``own_clade_mask_mode="all_pos"``).  Because sources never
   communicate across clades or layers, 1-hop and 2-hop leakage are
   architecturally impossible while unmasked flanks retain sister-clade context.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from metazoangpn.models.axial import (
    DEFAULT_DIST_SCALE,
    GAP,
    MASK_ID,
    VOCAB,
    RoPE,
    SwiGLU,
    build_row_key_mask,
)


# ---------------------------------------------------------------- UPGMA clade builder


@dataclass(frozen=True)
class CladeStructure:
    """Precomputed phylogenetic clade partition for an ``N``-species alignment."""

    n_species: int
    n_clades: int
    eff_thres: float
    clade_id: np.ndarray            # (N,) int64 in [0, C-1]
    in_clade_dist: np.ndarray       # (N,) float32 mean dist of species s to its clade
    in_clade_min_dist: np.ndarray   # (N,) float32 nearest-sister dist inside clade (de-duplication cue)
    clade_dist: np.ndarray          # (N, C) float32 mean dist of species s to clade c
    clade_size: np.ndarray          # (C,) float32 member count per clade


def build_clade_structure(
    pairwise: np.ndarray,
    clade_thres: float = 0.20,
    auto_ratio: float = 0.20,
    max_clade_size: int = 0,
) -> CladeStructure:
    """Build chaining-free average-linkage (UPGMA) phylogenetic clades.

    - ``clade_thres > 0``: fixed physical cap, adaptively shrunk on very shallow
      trees via ``min(clade_thres, auto_ratio * median_d)`` when ``auto_ratio > 0``.
    - ``clade_thres == 0``: singleton clades (1 species = 1 clade).
    - ``clade_thres < 0``: auto mode using ``min(0.20, auto_ratio * median_d)``.
    """
    pw = np.asarray(pairwise, dtype=np.float64)
    n = int(pw.shape[0])
    if n <= 1:
        return CladeStructure(
            n_species=n,
            n_clades=n,
            eff_thres=0.0,
            clade_id=np.arange(n, dtype=np.int64),
            in_clade_dist=np.zeros(n, dtype=np.float32),
            in_clade_min_dist=np.zeros(n, dtype=np.float32),
            clade_dist=np.zeros((n, n), dtype=np.float32),
            clade_size=np.ones(n, dtype=np.float32),
        )

    pw = 0.5 * (pw + pw.T)
    np.fill_diagonal(pw, 0.0)
    pw = np.maximum(pw, 0.0)

    tri = pw[np.triu_indices(n, k=1)]
    pos_tri = tri[tri > 0.0]
    med_d = float(np.median(pos_tri)) if pos_tri.size > 0 else 0.0
    if clade_thres == 0.0:
        eff_thres = 0.0
    else:
        cap = 0.20 if clade_thres < 0.0 else float(clade_thres)
        eff_thres = min(cap, float(auto_ratio) * med_d) if (auto_ratio > 0.0 and med_d > 0.0) else cap

    # Pure-NumPy UPGMA (average linkage): O(N^3) is <1 ms for N <= 500 and needs no scipy.
    clusters: list[list[int]] = [[i] for i in range(n)]
    if eff_thres > 0.0:
        dmat = pw.copy()
        np.fill_diagonal(dmat, np.inf)
        sizes = np.ones(n, dtype=np.float64)
        active = list(range(n))
        while len(active) > 1:
            sub = dmat[np.ix_(active, active)]
            flat_idx = int(np.argmin(sub))
            m = len(active)
            ai, aj = divmod(flat_idx, m)
            if ai == aj:
                break
            best_d = float(sub[ai, aj])
            if best_d > eff_thres:
                break
            ci, cj = active[ai], active[aj]
            if max_clade_size > 0 and (len(clusters[ci]) + len(clusters[cj])) > max_clade_size:
                dmat[ci, cj] = np.inf
                dmat[cj, ci] = np.inf
                continue
            si, sj = sizes[ci], sizes[cj]
            s_new = si + sj
            # Lance-Williams average-linkage distance update
            new_row = (si * dmat[ci] + sj * dmat[cj]) / s_new
            dmat[ci, :] = new_row
            dmat[:, ci] = new_row
            dmat[ci, ci] = np.inf
            sizes[ci] = s_new
            clusters[ci].extend(clusters[cj])
            clusters[cj] = []
            active.pop(aj)
        clusters = [sorted(c) for c in clusters if c]

    # Deterministic clade ordering by lowest member index (so species 0 is always clade 0)
    clusters.sort(key=lambda c: c[0])
    c_cnt = len(clusters)
    clade_id = np.empty(n, dtype=np.int64)
    clade_size = np.empty(c_cnt, dtype=np.float32)
    clade_dist = np.empty((n, c_cnt), dtype=np.float32)
    in_clade_dist = np.zeros(n, dtype=np.float32)
    in_clade_min_dist = np.zeros(n, dtype=np.float32)

    for cid, members in enumerate(clusters):
        idx = np.asarray(members, dtype=np.int64)
        clade_id[idx] = cid
        clade_size[cid] = float(len(members))
        clade_dist[:, cid] = pw[:, idx].mean(axis=1).astype(np.float32)
        if len(members) > 1:
            # Mean and nearest-neighbor distance of each member to the *other* members of its clade
            sub_pw = pw[np.ix_(idx, idx)].copy()
            in_clade_dist[idx] = (sub_pw.sum(axis=1) / float(len(members) - 1)).astype(np.float32)
            np.fill_diagonal(sub_pw, np.inf)
            in_clade_min_dist[idx] = sub_pw.min(axis=1).astype(np.float32)

    return CladeStructure(
        n_species=n,
        n_clades=c_cnt,
        eff_thres=float(eff_thres),
        clade_id=clade_id,
        in_clade_dist=in_clade_dist,
        in_clade_min_dist=in_clade_min_dist,
        clade_dist=clade_dist,
        clade_size=clade_size,
    )


def pack_clade_tensors(
    cs: CladeStructure,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Convert ``CladeStructure`` into GPU tensors consumed by ``CladeAxial``."""
    cid = torch.from_numpy(cs.clade_id).to(device=device, dtype=torch.long)
    clade_onehot = F.one_hot(cid, num_classes=cs.n_clades).to(dtype=torch.float32)  # (N, C)
    return {
        "clade_id": cid,
        "clade_onehot": clade_onehot,
        "in_clade_dist": torch.from_numpy(cs.in_clade_dist).to(device=device, dtype=torch.float32),
        "in_clade_min_dist": torch.from_numpy(cs.in_clade_min_dist).to(device=device, dtype=torch.float32),
        "clade_dist": torch.from_numpy(cs.clade_dist).to(device=device, dtype=torch.float32),
    }


# ---------------------------------------------------------------- building blocks


class RMSNorm(nn.Module):
    """Native fused C++/CUDA RMSNorm (eliminates fp32 upcast copies in bf16 training)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)


class DepthwiseGatedConvBlock(nn.Module):
    """Gated depthwise-separable 1D residual block along ungapped sequence axis (zero cross-species mixing)."""

    def __init__(self, dim: int, kernel_size: int = 7, dilation: int = 1, zero_init_out: bool = False) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.norm = nn.LayerNorm(dim)
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.pw_gate_up = nn.Linear(dim, dim * 2)
        self.pw_down = nn.Linear(dim, dim)
        if zero_init_out:
            nn.init.zeros_(self.pw_down.weight)
            nn.init.zeros_(self.pw_down.bias)

    def forward(self, x_mld: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x_mld: (M, L, D); valid_mask: optional (M, L, 1) masking trailing compacted gap slots to exact 0.0
        h = self.norm(x_mld)
        if valid_mask is not None:
            h = h * valid_mask
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        g, u = self.pw_gate_up(h).chunk(2, dim=-1)
        out = x_mld + self.pw_down(F.silu(g) * u)
        return out * valid_mask if valid_mask is not None else out


def compute_ungapped_perm(valid_ml: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable compaction permutation placing non-GAP tokens in exact genomic order ``0..K-1``."""
    perm = torch.argsort((~valid_ml).to(torch.int32), dim=1, stable=True)  # (M, L)
    ug_valid = valid_ml.gather(1, perm)  # (M, L) bool
    return perm, ug_valid


def apply_ungapped_conv_blocks(
    x_mld: torch.Tensor,
    valid_ml: torch.Tensor,
    blocks: nn.ModuleList,
    *,
    perm: torch.Tensor | None = None,
    ug_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run 1D conv blocks strictly on each row's ungapped contiguous DNA sequence.

    Guarantees exact bit-for-bit invariance at every aligned nucleotide when
    arbitrary MSA alignment ``GAP`` columns are inserted anywhere in the window.
    """
    if len(blocks) == 0:
        return x_mld
    if perm is None or ug_valid is None:
        perm, ug_valid = compute_ungapped_perm(valid_ml)
    d = x_mld.shape[-1]
    perm_d = perm.unsqueeze(-1).expand(-1, -1, d)
    ug_mask = ug_valid.unsqueeze(-1).to(x_mld.dtype)
    x_ug = x_mld.gather(1, perm_d) * ug_mask
    for blk in blocks:
        x_ug = blk(x_ug, valid_mask=ug_mask)
    x_rec = torch.empty_like(x_ug)
    x_rec.scatter_(1, perm_d, x_ug)
    return torch.where(valid_ml.unsqueeze(-1), x_rec, x_mld)


class SourceLocalEncoder(nn.Module):
    """Gap-invariant per-species local context encoder before Clade pooling.

    Compacts each source species to its own ungapped contiguous DNA bases before
    running ``±9 bp`` gated depthwise-separable convolutions, then scatters back
    to MSA columns and injects column indel-boundary cues ``gap_feat``.  Codons,
    splice sites, and TFBS motifs are never split by multi-species MSA gaps.
    """

    def __init__(self, d_src: int = 192, n_blocks: int = 2) -> None:
        super().__init__()
        self.d_src = int(d_src)
        self.embed = nn.Embedding(VOCAB, self.d_src)
        self.gap_proj = nn.Linear(3, self.d_src)
        nn.init.normal_(self.gap_proj.weight, std=1e-3)
        nn.init.zeros_(self.gap_proj.bias)
        dilations = [1, 2, 4][: max(0, int(n_blocks))]
        self.blocks = nn.ModuleList(
            [DepthwiseGatedConvBlock(self.d_src, kernel_size=7, dilation=d) for d in dilations]
        )
        self.norm = nn.LayerNorm(self.d_src)

    def forward(self, source_ids: torch.Tensor) -> torch.Tensor:
        """``source_ids: (B, L, N)`` -> ``(B, L, N, d_src)``."""
        b, l, n = source_ids.shape
        tok = source_ids.permute(0, 2, 1).contiguous()  # (B, N, L)
        valid_bnl = (tok != GAP).reshape(b * n, l)
        is_gap = (tok == GAP).to(torch.float32)
        # Replicate boundary padding keeps an all-gap row uniformly [1, 1, 1] at col 0 and L-1
        is_gap_pad = F.pad(is_gap.reshape(b * n, 1, l), (1, 1), mode="replicate").view(b, n, l + 2)
        left_gap = is_gap_pad[:, :, :-2]
        right_gap = is_gap_pad[:, :, 2:]
        gap_feat = torch.stack([is_gap, left_gap, right_gap], dim=-1)  # (B, N, L, 3)

        x_raw = self.embed(tok).reshape(b * n, l, self.d_src)
        x_conv = apply_ungapped_conv_blocks(x_raw, valid_bnl, self.blocks).view(b, n, l, self.d_src)
        x = self.norm(x_conv + self.gap_proj(gap_feat.to(x_conv.dtype)))
        return x.permute(0, 2, 1, 3).contiguous()  # (B, L, N, d_src)


class ContinuousFIREBias(nn.Module):
    """Physically scale-invariant per-head FIRE phylogenetic bias.

    Uses ``log1p(softplus(c_h) * d / dist_scale)`` (no per-tree ``max_dist``
    normalization) so branch lengths keep identical evolutionary meaning across
    shallow primate, vertebrate, and deep insect trees.
    """

    def __init__(self, in_extra: int, heads: int, hidden: int = 48) -> None:
        super().__init__()
        self.heads = int(heads)
        # Initialize softplus(c_raw) ~ 10.0 so log1p(10*d) resolves both d=0.05 and d=2.0
        self.c_raw = nn.Parameter(torch.full((1,), 10.0, dtype=torch.float32))
        self.mlp = nn.Sequential(
            nn.Linear(2 + in_extra, hidden),
            nn.SiLU(),
            nn.Linear(hidden, heads),
        )

    def forward(
        self,
        dist: torch.Tensor,
        extra: torch.Tensor | None = None,
        dist_scale: float = DEFAULT_DIST_SCALE,
    ) -> torch.Tensor:
        """``dist: (...,)`` -> ``(..., heads)``."""
        d = (dist.float() / float(dist_scale)).clamp(min=0.0)
        c = F.softplus(self.c_raw).clamp(min=1e-3)
        f_log = torch.log1p(c * d)
        feats = torch.stack([d, f_log], dim=-1)
        if extra is not None:
            feats = torch.cat([feats, extra.float()], dim=-1)
        return self.mlp(feats.to(self.mlp[0].weight.dtype))


class VectorizedCladePool(nn.Module):
    """Vectorized pure-GPU multi-head attention pooling from ``N`` species -> ``C`` clades.

    Keeps pooled clade representations at compact ``d_src`` width (avoiding
    redundant ``d_src -> dim -> cross_dim`` rank inflation) and explicitly
    masks window-absent (all-gap) species whenever >=1 sister in the same clade
    is present, cleanly separating missing assembly coverage from true local
    biological indels.
    """

    def __init__(self, d_src: int, pool_heads: int = 4) -> None:
        super().__init__()
        self.d_src = int(d_src)
        self.pool_heads = int(pool_heads)
        self.head_dim = self.d_src // self.pool_heads
        assert self.d_src % self.pool_heads == 0, f"d_src ({d_src}) must divide pool_heads ({pool_heads})"
        self.score_proj = nn.Linear(self.d_src, self.pool_heads)
        self.val_proj = nn.Linear(self.d_src, self.d_src)
        self.in_clade_fire = ContinuousFIREBias(in_extra=1, heads=self.pool_heads, hidden=32)
        self.obs_proj = nn.Linear(3, self.d_src)
        nn.init.normal_(self.obs_proj.weight, std=1e-3)
        nn.init.zeros_(self.obs_proj.bias)
        self.norm = nn.LayerNorm(self.d_src)

    def forward(
        self,
        src_h: torch.Tensor,         # (B, L, N, d_src)
        source_ids: torch.Tensor,    # (B, L, N)
        clade_id: torch.Tensor,      # (N,) long in [0, C-1]
        clade_onehot: torch.Tensor,  # (N, C) float32
        in_clade_dist: torch.Tensor, # (N,) float32
        in_clade_min_dist: torch.Tensor | None = None,  # (N,) float32 nearest-sister dist
        dist_scale: float = DEFAULT_DIST_SCALE,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return compact clade embeddings ``(B, L, C, d_src)`` and ``clade_present: (B, C)`` bool."""
        b, l, n, d_src = src_h.shape
        c = clade_onehot.shape[1]
        h = self.pool_heads
        dh = self.head_dim

        # Distinguish window-present species from completely absent (all-gap) species
        sp_present = (source_ids != GAP).any(dim=1)  # (B, N) bool
        sp_pres_f = sp_present.to(torch.float32)
        c_pres_cnt = torch.matmul(sp_pres_f, clade_onehot)  # (B, C)
        clade_present = c_pres_cnt > 0.5  # (B, C) bool
        # Active member: present in window, OR entire clade is absent (fallback so clade isn't all -inf)
        clade_has_pres = clade_present.gather(1, clade_id.unsqueeze(0).expand(b, n))  # (B, N)
        sp_active = sp_present | (~clade_has_pres)  # (B, N) bool

        # Per-species attention score with sub-clade redundancy weighting (mean + nearest-sister dist)
        s_scores = self.score_proj(src_h)
        min_d = (in_clade_dist if in_clade_min_dist is None else in_clade_min_dist).float() / float(dist_scale)
        t_bias = self.in_clade_fire(in_clade_dist, extra=min_d.unsqueeze(-1), dist_scale=dist_scale)  # (N, h)
        logits = (s_scores + t_bias[None, None, :, :]).float()
        logits = logits.masked_fill(~sp_active[:, None, :, None], -1e9)

        # Clade-segmented softmax over N -> C using O(B*L*N*h) scatter_reduce
        idx_exp = clade_id.view(1, 1, n, 1).expand(b, l, n, h)
        c_max = torch.full((b, l, c, h), float("-inf"), dtype=torch.float32, device=src_h.device)
        c_max.scatter_reduce_(2, idx_exp, logits, reduce="amax", include_self=False)
        w = torch.exp(logits - c_max.gather(2, idx_exp)) * sp_active[:, None, :, None].to(torch.float32)
        c_sum = torch.zeros((b, l, c, h), dtype=torch.float32, device=src_h.device)
        c_sum.scatter_add_(2, idx_exp, w)
        attn = (w / c_sum.gather(2, idx_exp).clamp(min=1e-9)).to(src_h.dtype)  # (B, L, N, h)

        val = self.val_proj(src_h).view(b, l, n, h, dh)
        weighted = (val * attn.unsqueeze(-1)).reshape(b, l, n, d_src)
        oh_d = clade_onehot.to(weighted.dtype)
        pooled = torch.matmul(weighted.reshape(b * l, n, d_src).transpose(1, 2), oh_d).transpose(1, 2)
        pooled = pooled.view(b, l, c, d_src)

        # 3 clean zero-leak clade occupancy cues:
        # [window_lineage_presence_frac, within_present_nongap_frac, within_present_acgt_frac]
        c_total = clade_onehot.sum(dim=0).clamp(min=1.0)  # (C,)
        pres_frac = (c_pres_cnt / c_total[None, :])[:, None, :].expand(b, l, c)  # (B, L, C)
        pres_denom = c_pres_cnt.clamp(min=1.0)[:, None, :]  # (B, 1, C)
        non_gap = ((source_ids != GAP) & sp_present[:, None, :]).to(torch.float32)
        obs_acgt = (((source_ids >= 1) & (source_ids <= 4)) & sp_present[:, None, :]).to(torch.float32)
        ng_frac = torch.matmul(non_gap, clade_onehot) / pres_denom
        acgt_frac = torch.matmul(obs_acgt, clade_onehot) / pres_denom
        obs_feat = torch.stack([pres_frac, ng_frac, acgt_frac], dim=-1).to(pooled.dtype)  # (B, L, C, 3)
        return self.norm(pooled + self.obs_proj(obs_feat)), clade_present


def hollow_ungapped_flank_sum(
    val_btlk: torch.Tensor,     # (BT, L, K) float32, 0 on GAP positions
    perm_bt: torch.Tensor,      # (BT, L) long
    ug_valid_bt: torch.Tensor,  # (BT, L) bool
    flank_radius: int = 10,
) -> torch.Tensor:
    """Hollow ``±flank_radius`` sum strictly on ungapped target bases, scattered back to MSA cols."""
    bt, l, k_ch = val_btlk.shape
    r = int(flank_radius)
    win = 2 * r + 1
    perm_k = perm_bt.unsqueeze(-1).expand(-1, -1, k_ch)
    ug_mask = ug_valid_bt.unsqueeze(-1).to(val_btlk.dtype)
    v_ug = val_btlk.gather(1, perm_k) * ug_mask
    v_flat = v_ug.transpose(1, 2).reshape(bt * k_ch, 1, l)
    f_ug = (
        float(win) * F.avg_pool1d(v_flat, kernel_size=win, stride=1, padding=r, count_include_pad=True)
        - v_flat
    ).clamp(min=0.0)
    f_ug = f_ug.view(bt, k_ch, l).transpose(1, 2) * ug_mask
    out = torch.zeros_like(val_btlk)
    out.scatter_(1, perm_k, f_ug)
    return out


def build_target_clade_local_homology(
    target_ids: torch.Tensor,    # (B, L, T)
    source_ids: torch.Tensor,    # (B, L, N)
    clade_onehot: torch.Tensor,  # (N, C)
    target_mask_pos: torch.Tensor | None = None,  # (B, L, T) bool
    flank_radius: int = 10,
    perm_bt: torch.Tensor | None = None,
    ug_valid_bt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gap-invariant & mask-rate-invariant window and ``±flank_radius`` target-clade homology.

    Normalizes ``local_ov`` and ``flank_ov`` by the target's actual unmasked ACGT
    count (eliminating the ~2x shift between 40%-gapped/17%-masked training MSAs
    and 0%-gapped/0.8%-masked ``multiz100way`` inference windows) and computes
    hollow ``±flank_radius`` flanks strictly on ungapped target coordinates.

    Returns:
      - ``tc_local``: ``(B, T, C, 2)`` float32 ``[window_id, window_ov]``
      - ``tc_flank``: ``(B, L, T, C, 2)`` float32 ``[flank_id, flank_ov]``
    """
    b, l, t = target_ids.shape
    bt = b * t
    c = clade_onehot.shape[1]

    if perm_bt is None or ug_valid_bt is None:
        valid_btl = (target_ids.permute(0, 2, 1).reshape(bt, l) != GAP)
        perm_bt, ug_valid_bt = compute_ungapped_perm(valid_btl)

    t_obs_b = (target_ids >= 1) & (target_ids <= 4)
    if target_mask_pos is not None:
        t_obs_b = t_obs_b & (~target_mask_pos.bool())
    t_obs = t_obs_b.to(torch.float32)  # (B, L, T)
    s_obs = ((source_ids >= 1) & (source_ids <= 4)).to(torch.float32)  # (B, L, N)

    t_oh = F.one_hot(target_ids.clamp(0, 5), num_classes=6)[..., 1:5].to(torch.float32) * t_obs.unsqueeze(-1)
    s_oh = F.one_hot(source_ids.clamp(0, 5), num_classes=6)[..., 1:5].to(torch.float32)  # (B, L, N, 4)

    oh_f = clade_onehot.to(torch.float32)  # (N, C)
    c_base_cnt = torch.matmul(s_oh.permute(0, 1, 3, 2), oh_f)  # (B, L, 4, C)
    c_obs_cnt = torch.matmul(s_obs, oh_f)                      # (B, L, C)
    c_base_prob = c_base_cnt / c_obs_cnt.clamp(min=1.0).unsqueeze(2)  # (B, L, 4, C)
    c_has_obs = (c_obs_cnt > 0.0).to(torch.float32)            # (B, L, C)

    # Position-wise (B, L, T, C) exact unmasked agreement & co-observation
    pos_match = torch.matmul(t_oh, c_base_prob)  # (B, L, T, C)
    pos_ov = t_obs.unsqueeze(-1) * c_has_obs.unsqueeze(2)  # (B, L, T, C)

    matches = pos_match.sum(dim=1)                  # (B, T, C)
    overlap = pos_ov.sum(dim=1)                     # (B, T, C)
    t_obs_tot = t_obs.sum(dim=1).unsqueeze(-1)      # (B, T, 1): unmasked target bases
    local_id = matches / overlap.clamp(min=1.0)
    local_ov = overlap / t_obs_tot.clamp(min=1.0)
    tc_local = torch.stack([local_id, local_ov], dim=-1)  # (B, T, C, 2)

    # Hollow ±flank_radius on ungapped target bases, normalized by target's unmasked flank bases
    pm_btlc = pos_match.permute(0, 2, 1, 3).reshape(bt, l, c)
    po_btlc = pos_ov.permute(0, 2, 1, 3).reshape(bt, l, c)
    to_btl1 = t_obs.permute(0, 2, 1).reshape(bt, l, 1)

    f_match = hollow_ungapped_flank_sum(pm_btlc, perm_bt, ug_valid_bt, flank_radius=flank_radius)
    f_ov = hollow_ungapped_flank_sum(po_btlc, perm_bt, ug_valid_bt, flank_radius=flank_radius)
    f_t_obs = hollow_ungapped_flank_sum(to_btl1, perm_bt, ug_valid_bt, flank_radius=flank_radius)

    flank_id = (f_match / f_ov.clamp(min=1.0)).view(b, t, l, c).permute(0, 2, 1, 3)
    flank_ov = (f_ov / f_t_obs.clamp(min=1.0)).view(b, t, l, c).permute(0, 2, 1, 3)
    tc_flank = torch.stack([flank_id, flank_ov], dim=-1)  # (B, L, T, C, 2)
    return tc_local, tc_flank


def build_clade_evo_ctx(
    target_ids: torch.Tensor,         # (B, L, T)
    source_ids: torch.Tensor,         # (B, L, N)
    clade_onehot: torch.Tensor,       # (N, C) float32
    own_clade: torch.Tensor,          # (B, T, C) bool
    clade_present: torch.Tensor,      # (B, C) bool
    tc_dist: torch.Tensor,            # (B, T, C) float32
    *,
    target_mask_pos: torch.Tensor,    # (B, L, T) bool
    msa_drop_mask: torch.Tensor | None = None,      # (B,) bool
    evo_ctx_drop_mask: torch.Tensor | None = None,  # (B,) bool
    col_prior: float = 0.25,
    dist_scale: float = DEFAULT_DIST_SCALE,
    flank_radius: int = 10,
    perm_bt: torch.Tensor | None = None,
    ug_valid_bt: torch.Tensor | None = None,
) -> torch.Tensor:
    """Clade-balanced, gap-invariant 9-dim zero-leak evolutionary profile ``(B, T, L, 9)``."""
    b, l, t = target_ids.shape
    bt = b * t
    if perm_bt is None or ug_valid_bt is None:
        valid_btl = (target_ids.permute(0, 2, 1).reshape(bt, l) != GAP)
        perm_bt, ug_valid_bt = compute_ungapped_perm(valid_btl)

    sp_present = (source_ids != GAP).any(dim=1)  # (B, N)
    s_obs = (((source_ids >= 1) & (source_ids <= 4)) & sp_present[:, None, :]).to(torch.float32)  # (B, L, N)
    s_oh = F.one_hot(source_ids.clamp(0, 5), num_classes=6)[..., 1:5].to(torch.float32) * s_obs.unsqueeze(-1)

    oh_f = clade_onehot.to(torch.float32)  # (N, C)
    c_obs_cnt = torch.matmul(s_obs, oh_f)  # (B, L, C)
    c_has_acgt = (c_obs_cnt > 0.0).to(torch.float32)  # (B, L, C)
    c_base_prob = torch.matmul(s_oh.permute(0, 1, 3, 2), oh_f) / c_obs_cnt.clamp(min=1.0).unsqueeze(2)  # (B, L, 4, C)

    # Strictly exclude own_clade and window-absent (all-GAP) clades -> exact outgroup-addition invariance & 0 leak
    allow_tc = (~own_clade) & clade_present[:, None, :]  # (B, T, C)
    if msa_drop_mask is not None:
        allow_tc = allow_tc & (~msa_drop_mask.to(device=target_ids.device, dtype=torch.bool)).view(b, 1, 1)
    if evo_ctx_drop_mask is not None:
        allow_tc = allow_tc & (~evo_ctx_drop_mask.to(device=target_ids.device, dtype=torch.bool)).view(b, 1, 1)
    allow_f = allow_tc.to(torch.float32)  # (B, T, C)

    allow_bct = allow_f.transpose(1, 2)  # (B, C, T)
    base_cnt = torch.matmul(c_base_prob, allow_bct[:, None, :, :]).permute(0, 1, 3, 2)  # (B, L, T, 4)
    c_eff = torch.matmul(c_has_acgt, allow_bct).unsqueeze(-1)  # (B, L, T, 1)

    if col_prior > 0.0:
        p4 = (base_cnt + float(col_prior)) / (c_eff + 4.0 * float(col_prior))
    else:
        p4 = base_cnt / c_eff.clamp(min=1.0)
    col_entropy = -(p4 * p4.clamp(min=1e-9).log()).sum(dim=-1, keepdim=True) / math.log(4.0)

    c_avail = allow_f.sum(dim=-1)[:, None, :, None].expand(b, l, t, 1)  # (B, L, T, 1)
    rel_cov = c_eff / c_avail.clamp(min=1.0)

    d_norm = (tc_dist.float() / float(dist_scale)).clamp(min=0.0)  # (B, T, C)
    aw_bct = (allow_f * d_norm).transpose(1, 2)  # (B, C, T)
    d_obs = torch.matmul(c_has_acgt, aw_bct).unsqueeze(-1)  # (B, L, T, 1)
    d_avail = (allow_f * d_norm).sum(dim=-1)[:, None, :, None].expand(b, l, t, 1)
    tree_cov = d_obs / d_avail.clamp(min=1e-6)

    has_far = (c_eff > 0.0).to(torch.float32)  # (B, L, T, 1)
    t_unmasked = (((target_ids >= 1) & (target_ids <= 4)) & (~target_mask_pos.bool())).to(torch.float32)  # (B, L, T)
    t_oh = F.one_hot(target_ids.clamp(0, 5), num_classes=6)[..., 1:5].to(torch.float32) * t_unmasked.unsqueeze(-1)
    self_agree = (p4 * t_oh).sum(dim=-1, keepdim=True) * has_far  # strictly 0 at masked pos, GAP, and c_eff==0

    sa_valid = (t_unmasked * has_far.squeeze(-1)).permute(0, 2, 1).reshape(bt, l, 1)
    sa_val = (self_agree.squeeze(-1).permute(0, 2, 1).reshape(bt, l, 1)) * sa_valid
    fa_sum = hollow_ungapped_flank_sum(sa_val, perm_bt, ug_valid_bt, flank_radius=flank_radius)
    fa_cnt = hollow_ungapped_flank_sum(sa_valid, perm_bt, ug_valid_bt, flank_radius=flank_radius)
    flank_agree = (fa_sum / fa_cnt.clamp(min=1.0)).view(b, t, l, 1).permute(0, 2, 1, 3)

    ctx_blt = torch.cat([p4, col_entropy, rel_cov, tree_cov, self_agree, flank_agree], dim=-1)  # (B, L, T, 9)
    return ctx_blt.permute(0, 2, 1, 3).contiguous()  # (B, T, L, 9)


class TargetRowAttention(nn.Module):
    """Per-target Multi-Scale RoPE RowAttention with fused QKVG, contiguous QK-Norm, and V0 Residual."""

    def __init__(
        self,
        dim: int,
        heads: int,
        *,
        layer_idx: int = 0,
        multiscale_rope: bool = True,
        row_gate: bool = True,
        value_residual: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.layer_idx = int(layer_idx)
        self.row_gate = bool(row_gate)
        self.use_value_residual = bool(value_residual) and (self.layer_idx > 0)
        # Single fused GEMM for Q, K, V, and optional Qwen G1 SDPA output gate
        proj_out = (self.dim * 4) if self.row_gate else (self.dim * 3)
        self.qkvg = nn.Linear(self.dim, proj_out)
        if self.row_gate:
            with torch.no_grad():
                self.qkvg.weight[self.dim * 3 :].zero_()
                self.qkvg.bias[self.dim * 3 :].fill_(1.0)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        if self.use_value_residual:
            self.v_res_logit = nn.Parameter(torch.ones(1, self.heads, 1, 1))
        else:
            self.v_res_logit = None
        self.out = nn.Linear(self.dim, self.dim)
        self.rope = RoPE(self.head_dim, heads=self.heads, multiscale=multiscale_rope)

    def forward(
        self,
        x_btld: torch.Tensor,  # (B*T, L, D)
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_mask: torch.Tensor,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bt, l, d = x_btld.shape
        if self.row_gate:
            qkv, g_raw = self.qkvg(x_btld).split([d * 3, d], dim=-1)
        else:
            qkv, g_raw = self.qkvg(x_btld), None
        q, k, v = qkv.view(bt, l, 3, self.heads, self.head_dim).unbind(2)  # (BT, L, h, dh)
        # Apply fused RMSNorm on contiguous last-dim layout before head transpose
        q = self.q_norm(q.contiguous()).transpose(1, 2)
        k = self.k_norm(k.contiguous()).transpose(1, 2)
        v = v.transpose(1, 2)
        v0_next = v if v0 is None else v0
        if self.v_res_logit is not None and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = lam * v + (1.0 - lam) * v0
        q, k = self.rope(q, k, cos=cos, sin=sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        out_flat = out.transpose(1, 2).reshape(bt, l, d)
        if g_raw is not None:
            out_flat = out_flat * torch.sigmoid(g_raw)
        return self.out(out_flat), v0_next


class CladeKVBank(nn.Module):
    """Shared Clade KV projection + contiguous RMSNorm across a stage of transformer layers.

    Because ``src_blcd`` is static across layers, sharing 2 stage KV banks
    (early layers 0..L/2-1, deep layers L/2..L-1; YOCO / CLA style) eliminates
    6 redundant ``(B, L, C)`` KV projections & 3.5+ GB of duplicate saved
    activations while keeping 100% independent per-layer queries, FIRE biases,
    differential noise gates, and output projections.
    """

    def __init__(self, d_src: int, cross_heads: int, head_dim: int) -> None:
        super().__init__()
        self.cross_heads = int(cross_heads)
        self.head_dim = int(head_dim)
        self.kv_proj = nn.Linear(int(d_src), self.cross_heads * self.head_dim * 2)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, src_blcd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, l, c, _ = src_blcd.shape
        h, dh = self.cross_heads, self.head_dim
        k, v = self.kv_proj(src_blcd).view(b, l, c, 2, h, dh).unbind(3)
        k = self.k_norm(k.contiguous()).permute(0, 1, 3, 2, 4).contiguous()  # (B, L, h, C, dh)
        v = v.permute(0, 1, 3, 2, 4).contiguous()                            # (B, L, h, C, dh)
        return k, v


class CladeCrossAttention(nn.Module):
    """Target (T) -> Clade-Pooled Sources (C) Cross-Attention with fused DIFF V2 noise cancellation."""

    def __init__(
        self,
        dim: int,
        heads: int,
        d_src: int,
        cross_heads: int | None = None,
        extra_pair_dim: int = 2,
        diff_cross: bool = True,
    ) -> None:
        super().__init__()
        self.head_dim = dim // int(heads)
        self.cross_heads = int(cross_heads) if cross_heads is not None else max(1, int(heads) // 2)
        self.inner_dim = self.cross_heads * self.head_dim
        self.diff_cross = bool(diff_cross)
        self.q_heads = (2 * self.cross_heads) if self.diff_cross else self.cross_heads
        self.q_dim = self.q_heads * self.head_dim
        self.scale = self.head_dim ** -0.5

        # Single fused GEMM on target x_btld for Q + optional DIFF-V2 lambda + output gate
        lam_dim = self.cross_heads if self.diff_cross else 0
        self.qlg_proj = nn.Linear(dim, self.q_dim + lam_dim + self.inner_dim)
        with torch.no_grad():
            if self.diff_cross:
                self.qlg_proj.weight[self.q_dim : self.q_dim + lam_dim].zero_()
                self.qlg_proj.bias[self.q_dim : self.q_dim + lam_dim].fill_(-1.2)
            self.qlg_proj.weight[self.q_dim + lam_dim :].zero_()
            self.qlg_proj.bias[self.q_dim + lam_dim :].fill_(1.0)

        self.q_norm = RMSNorm(self.head_dim)
        self.fire_bias = ContinuousFIREBias(in_extra=extra_pair_dim, heads=self.q_heads, hidden=48)
        self.flank_bias_w = nn.Parameter(torch.zeros(2, self.q_heads))
        self.out = nn.Linear(self.inner_dim, dim)

    def forward(
        self,
        x_btld: torch.Tensor,            # (B, T, L, D)
        k_blhcd: torch.Tensor,           # (B, L, h, C, dh) pre-projected & normalized
        v_blhcd: torch.Tensor,           # (B, L, h, C, dh)
        tc_dist: torch.Tensor,           # (B, T, C)
        tc_local: torch.Tensor,          # (B, T, C, 2)
        tc_flank: torch.Tensor,          # (B, L, T, C, 2)
        cross_mask_bias: torch.Tensor,   # (B, 1_or_L, 1, T, C) additive (0 or -inf)
        has_any_key: torch.Tensor,       # (B, 1_or_L, T, 1) compute_dtype (0 when all clades blocked)
        dist_scale: float = DEFAULT_DIST_SCALE,
    ) -> torch.Tensor:
        b, t, l, _ = x_btld.shape
        c = k_blhcd.shape[3]
        h = self.cross_heads
        dh = self.head_dim

        if self.diff_cross:
            q_raw, lam_raw, gate_raw = self.qlg_proj(x_btld).split([self.q_dim, h, self.inner_dim], dim=-1)
            q = self.q_norm(q_raw.view(b, t, l, h, 2, dh)).permute(0, 2, 3, 4, 1, 5).reshape(b, l, h, 2 * t, dh)
            scores = (torch.matmul(q, k_blhcd.transpose(-1, -2)) * self.scale).view(b, l, h, 2, t, c)
            bias = self.fire_bias(tc_dist, extra=tc_local, dist_scale=dist_scale).view(b, t, c, h, 2).permute(0, 3, 4, 1, 2)[:, None]
            flank_b = torch.matmul(tc_flank.to(q.dtype), self.flank_bias_w.to(q.dtype)).view(b, l, t, c, h, 2).permute(0, 1, 4, 5, 2, 3)
            scores = (scores + bias.to(scores.dtype) + flank_b.to(scores.dtype) + cross_mask_bias.to(scores.dtype).unsqueeze(3)).reshape(b, l, h, 2 * t, c)
            attn = torch.softmax(scores.float(), dim=-1).to(v_blhcd.dtype)
            out_pair = torch.matmul(attn, v_blhcd).view(b, l, h, 2, t, dh)
            lam = torch.sigmoid(lam_raw).permute(0, 2, 3, 1).unsqueeze(-1).to(out_pair.dtype)  # (B, L, h, T, 1)
            out = out_pair[:, :, :, 0] - lam * out_pair[:, :, :, 1]  # (B, L, h, T, dh)
        else:
            q_raw, gate_raw = self.qlg_proj(x_btld).split([self.q_dim, self.inner_dim], dim=-1)
            q = self.q_norm(q_raw.view(b, t, l, h, dh)).permute(0, 2, 3, 1, 4)
            bias = self.fire_bias(tc_dist, extra=tc_local, dist_scale=dist_scale).permute(0, 3, 1, 2)[:, None]
            flank_b = torch.matmul(tc_flank.to(q.dtype), self.flank_bias_w.to(q.dtype)).permute(0, 1, 4, 2, 3)
            scores = torch.matmul(q, k_blhcd.transpose(-1, -2)) * self.scale
            scores = scores + bias.to(scores.dtype) + flank_b.to(scores.dtype) + cross_mask_bias.to(scores.dtype)
            attn = torch.softmax(scores.float(), dim=-1).to(v_blhcd.dtype)
            out = torch.matmul(attn, v_blhcd)

        out = out.permute(0, 3, 1, 2, 4).reshape(b, t, l, self.inner_dim)
        out = out * has_any_key.permute(0, 2, 1, 3).to(out.dtype)
        out = out * torch.sigmoid(gate_raw)
        return self.out(out)


class CladeAxialBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        ffn: int,
        d_src: int,
        *,
        layer_idx: int = 0,
        cross_heads: int | None = None,
        multiscale_rope: bool = True,
        row_gate: bool = True,
        value_residual: bool = True,
        diff_cross: bool = True,
    ) -> None:
        super().__init__()
        self.row_norm = nn.LayerNorm(dim)
        self.row_attn = TargetRowAttention(
            dim, heads, layer_idx=layer_idx, multiscale_rope=multiscale_rope,
            row_gate=row_gate, value_residual=value_residual,
        )
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attn = CladeCrossAttention(
            dim, heads, d_src=d_src, cross_heads=cross_heads, extra_pair_dim=2, diff_cross=diff_cross,
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, ffn)

    def forward(
        self,
        x_btld: torch.Tensor,
        k_blhcd: torch.Tensor,
        v_blhcd: torch.Tensor,
        tc_dist: torch.Tensor,
        tc_local: torch.Tensor,
        tc_flank: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        row_key_mask: torch.Tensor,
        cross_mask_bias: torch.Tensor,
        has_any_key: torch.Tensor,
        v0: torch.Tensor | None = None,
        dist_scale: float = DEFAULT_DIST_SCALE,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, l, d = x_btld.shape
        row_delta, v0_next = self.row_attn(
            self.row_norm(x_btld).reshape(b * t, l, d),
            cos=cos,
            sin=sin,
            key_mask=row_key_mask,
            v0=v0,
        )
        x_btld = x_btld + row_delta.view(b, t, l, d)
        x_btld = x_btld + self.cross_attn(
            self.cross_norm(x_btld),
            k_blhcd,
            v_blhcd,
            tc_dist,
            tc_local,
            tc_flank,
            cross_mask_bias=cross_mask_bias,
            has_any_key=has_any_key,
            dist_scale=dist_scale,
        )
        x_btld = x_btld + self.ffn(self.ffn_norm(x_btld))
        return x_btld, v0_next


class CladeAxialMSA(nn.Module):
    """Species-Agnostic Clade-Cross Axial MSA Transformer (v6-small, ~33.96M)."""

    def __init__(
        self,
        dim: int = 512,
        heads: int = 8,
        layers: int = 8,
        ffn: int = 1408,
        cross_heads: int | None = None,
        d_src: int = 192,
        src_conv_blocks: int = 2,
        tgt_conv_blocks: int = 1,
        pool_heads: int = 4,
        stats_dim: int = 0,
        stats_dropout: float = 0.0,
        multiscale_rope: bool = True,
        own_clade_mask_mode: str = "all_pos",
        clade_evo_ctx: bool = True,
        col_prior: float = 0.25,
        row_gate: bool = True,
        value_residual: bool = True,
        diff_cross: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.cross_heads = int(cross_heads) if cross_heads is not None else max(1, int(heads) // 2)
        self.layers = int(layers)
        self.ffn = int(ffn)
        self.d_src = int(d_src)
        self.src_conv_blocks = int(src_conv_blocks)
        self.tgt_conv_blocks = int(tgt_conv_blocks)
        self.pool_heads = int(pool_heads)
        self.stats_dim = int(stats_dim)
        self.stats_dropout = float(stats_dropout)
        self.multiscale_rope = bool(multiscale_rope)
        assert own_clade_mask_mode in ("masked_pos", "all_pos", "hybrid")
        self.own_clade_mask_mode = own_clade_mask_mode
        self.use_clade_evo_ctx = bool(clade_evo_ctx)
        self.col_prior = float(col_prior)
        self.row_gate = bool(row_gate)
        self.value_residual = bool(value_residual)
        self.diff_cross = bool(diff_cross)

        self.target_embed = nn.Embedding(VOCAB, dim)
        self.target_local_convs = nn.ModuleList(
            [
                DepthwiseGatedConvBlock(dim, kernel_size=7, dilation=d, zero_init_out=True)
                for d in [1, 2][: max(0, self.tgt_conv_blocks)]
            ]
        )
        self.target_gap_proj = nn.Linear(2, dim)
        nn.init.normal_(self.target_gap_proj.weight, std=1e-3)
        nn.init.zeros_(self.target_gap_proj.bias)

        if self.use_clade_evo_ctx:
            self.evo_ctx_proj = nn.Linear(9, dim)
            nn.init.normal_(self.evo_ctx_proj.weight, std=1e-3)
            nn.init.zeros_(self.evo_ctx_proj.bias)
        else:
            self.evo_ctx_proj = None

        if self.stats_dim > 0:
            self.stats_proj = nn.Linear(self.stats_dim, dim)
            nn.init.normal_(self.stats_proj.weight, std=1e-3)
            nn.init.zeros_(self.stats_proj.bias)
        else:
            self.stats_proj = None

        self.source_encoder = SourceLocalEncoder(d_src=self.d_src, n_blocks=self.src_conv_blocks)
        self.clade_pool = VectorizedCladePool(d_src=self.d_src, pool_heads=self.pool_heads)
        n_kv_banks = 2 if layers >= 2 else 1
        self.clade_kv_banks = nn.ModuleList(
            [CladeKVBank(self.d_src, self.cross_heads, dim // heads) for _ in range(n_kv_banks)]
        )

        self.blocks = nn.ModuleList(
            [
                CladeAxialBlock(
                    dim, heads, ffn, d_src=self.d_src,
                    layer_idx=idx,
                    cross_heads=self.cross_heads,
                    multiscale_rope=multiscale_rope,
                    row_gate=self.row_gate,
                    value_residual=self.value_residual,
                    diff_cross=self.diff_cross,
                )
                for idx in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, VOCAB)

    def forward_hidden(
        self,
        target_ids: torch.Tensor,          # (B, L, T)
        source_ids: torch.Tensor,          # (B, L, N)
        target_species: torch.Tensor,      # (B, T) long species indices in [0, N-1]
        clade_id: torch.Tensor,            # (N,) long in [0, C-1]
        clade_onehot: torch.Tensor,        # (N, C) float32
        in_clade_dist: torch.Tensor,       # (N,) float32
        clade_dist: torch.Tensor,          # (N, C) float32
        *,
        in_clade_min_dist: torch.Tensor | None = None,  # (N,) float32
        target_mask_pos: torch.Tensor | None = None,    # (B, L, T) bool
        target_stats: torch.Tensor | None = None,       # (B, T, stats_dim) float32
        msa_drop_mask: torch.Tensor | None = None,      # (B,) bool: True => pure N=1 single-sequence mode
        evo_ctx_drop_mask: torch.Tensor | None = None,  # (B,) bool: True => drop 9-dim clade_evo_ctx to prior
        dist_scale: float = DEFAULT_DIST_SCALE,
    ) -> torch.Tensor:
        """Return target hidden states ``(B, L, T, D)``."""
        b, l, t = target_ids.shape
        bt = b * t
        c = clade_onehot.shape[1]
        device = target_ids.device

        # 1. Target embeddings + ungapped local motif/codon conv + ungapped Multi-Scale RoPE
        tok_btl = target_ids.permute(0, 2, 1).contiguous()  # (B, T, L)
        flat_t = tok_btl.reshape(bt, l)
        valid_t = flat_t != GAP
        perm_bt, ug_valid_bt = compute_ungapped_perm(valid_t)
        pos_t = torch.cumsum(valid_t.long(), dim=1)  # fixed monotonic gap pos (v3+ winner)
        cos, sin = self.blocks[0].row_attn.rope.precompute(pos_t)
        row_key_mask = build_row_key_mask(valid_t, legacy_eye_mask=False)

        is_gap = (tok_btl == GAP).to(torch.float32)
        gap_edge = torch.stack(
            [F.pad(is_gap[:, :, :-1], (1, 0), value=0.0), F.pad(is_gap[:, :, 1:], (0, 1), value=0.0)],
            dim=-1,
        )
        x = self.target_embed(tok_btl)  # (B, T, L, D)
        if len(self.target_local_convs) > 0:
            x = apply_ungapped_conv_blocks(
                x.reshape(bt, l, self.dim), valid_t, self.target_local_convs,
                perm=perm_bt, ug_valid=ug_valid_bt,
            ).view(b, t, l, self.dim)
        x = x + self.target_gap_proj(gap_edge.to(x.dtype))
        if self.stats_proj is not None and target_stats is not None:
            st = target_stats.to(device=device, dtype=x.dtype)
            if self.training and self.stats_dropout > 0.0:
                keep = (torch.rand((b, t, 1), device=device) >= self.stats_dropout).to(st.dtype)
                st = st * keep
            x = x + self.stats_proj(st).unsqueeze(2)

        # 2. Gap-invariant source local encoding + vectorized Clade attention pooling (compact d_src)
        src_h = self.source_encoder(source_ids)  # (B, L, N, d_src)
        src_clade, clade_present = self.clade_pool(
            src_h, source_ids, clade_id, clade_onehot, in_clade_dist,
            in_clade_min_dist=in_clade_min_dist, dist_scale=dist_scale,
        )  # (B, L, C, d_src), (B, C) bool

        # 3. Target-to-Clade distances, gap-invariant window + ±10 bp flank homology, and cross-attention mask
        tc_dist = clade_dist[target_species]  # (B, T, C)
        m_pos = (target_ids == MASK_ID) if target_mask_pos is None else target_mask_pos.bool()
        tc_local, tc_flank = build_target_clade_local_homology(
            target_ids, source_ids, clade_onehot, target_mask_pos=m_pos,
            perm_bt=perm_bt, ug_valid_bt=ug_valid_bt,
        )  # (B, T, C, 2), (B, L, T, C, 2)

        target_clades = clade_id[target_species]  # (B, T)
        own_clade = F.one_hot(target_clades, num_classes=c).bool()  # (B, T, C)
        if self.evo_ctx_proj is not None:
            evo_ctx = build_clade_evo_ctx(
                target_ids,
                source_ids,
                clade_onehot,
                own_clade,
                clade_present,
                tc_dist,
                target_mask_pos=m_pos,
                msa_drop_mask=msa_drop_mask,
                evo_ctx_drop_mask=evo_ctx_drop_mask,
                col_prior=self.col_prior,
                dist_scale=dist_scale,
                perm_bt=perm_bt,
                ug_valid_bt=ug_valid_bt,
            )  # (B, T, L, 9)
            x = x + self.evo_ctx_proj(evo_ctx.to(x.dtype))

        clade_sizes = clade_onehot.sum(dim=0)  # (C,)
        own_has_sisters = (clade_sizes[target_clades] > 1.5)  # (B, T)
        if self.own_clade_mask_mode == "all_pos":
            allowed = (~own_clade)[:, None, :, :]  # (B, 1, T, C)
        elif self.own_clade_mask_mode == "hybrid" and self.training:
            # 50/50 per-example mix of all_pos and masked_pos so both inference modes stay in-distribution
            use_all = (torch.rand((b, 1, 1), device=device) < 0.5)
            block_own = (m_pos | (~own_has_sisters)[:, None, :] | use_all).unsqueeze(-1) & own_clade[:, None, :, :]
            allowed = ~block_own  # (B, L, T, C)
        else:
            # masked_pos (and eval fallback of hybrid): block own clade at masked positions & singletons
            block_own = (m_pos | (~own_has_sisters)[:, None, :]).unsqueeze(-1) & own_clade[:, None, :, :]
            allowed = ~block_own  # (B, L, T, C)

        # Mask completely absent (window all-gap) source clades so adding unaligned outgroups
        # (N=50 -> N=100 -> N=447) causes 0.0 softmax dilution and primate-only windows invoke N=1 cleanly
        allowed = allowed & clade_present[:, None, None, :]

        if msa_drop_mask is not None:
            keep_msa = (~msa_drop_mask.to(device=device, dtype=torch.bool)).view(b, 1, 1, 1)
            allowed = allowed & keep_msa

        # Track positions with >= 1 unmasked clade; open slot 0 in SDPA to prevent NaN (output is zeroed below)
        has_any_bool = allowed.any(dim=-1, keepdim=True)  # (B, 1_or_L, T, 1)
        safe_allowed = allowed.clone()
        safe_allowed[..., 0] = safe_allowed[..., 0] | (~has_any_bool.squeeze(-1))

        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x.is_cuda and torch.is_autocast_enabled())
            else x.dtype
        )
        cos = cos.to(compute_dtype)
        sin = sin.to(compute_dtype)
        cross_mask_bias = (
            torch.zeros(safe_allowed.shape, dtype=compute_dtype, device=device)
            .masked_fill_(~safe_allowed, float("-inf"))
            .unsqueeze(2)
        )  # (B, 1_or_L, 1, T, C)
        has_any_key = has_any_bool.to(compute_dtype)

        kv_stages = [bank(src_clade) for bank in self.clade_kv_banks]
        mid_layer = max(1, self.layers // 2)
        v0 = None
        for idx, blk in enumerate(self.blocks):
            k_st, v_st = kv_stages[0 if (len(kv_stages) == 1 or idx < mid_layer) else 1]
            x, v0 = blk(
                x,
                k_st,
                v_st,
                tc_dist,
                tc_local,
                tc_flank,
                cos=cos,
                sin=sin,
                row_key_mask=row_key_mask,
                cross_mask_bias=cross_mask_bias,
                has_any_key=has_any_key,
                v0=v0,
                dist_scale=dist_scale,
            )
        return x.permute(0, 2, 1, 3).contiguous()  # (B, L, T, D)

    def forward(
        self,
        target_ids: torch.Tensor,
        source_ids: torch.Tensor,
        target_species: torch.Tensor,
        clade_id: torch.Tensor,
        clade_onehot: torch.Tensor,
        in_clade_dist: torch.Tensor,
        clade_dist: torch.Tensor,
        *,
        in_clade_min_dist: torch.Tensor | None = None,
        target_mask_pos: torch.Tensor | None = None,
        target_stats: torch.Tensor | None = None,
        msa_drop_mask: torch.Tensor | None = None,
        evo_ctx_drop_mask: torch.Tensor | None = None,
        dist_scale: float = DEFAULT_DIST_SCALE,
        mask_sel: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
        query_target: int = 0,
    ) -> torch.Tensor:
        h = self.forward_hidden(
            target_ids,
            source_ids,
            target_species,
            clade_id,
            clade_onehot,
            in_clade_dist,
            clade_dist,
            in_clade_min_dist=in_clade_min_dist,
            target_mask_pos=target_mask_pos,
            target_stats=target_stats,
            msa_drop_mask=msa_drop_mask,
            evo_ctx_drop_mask=evo_ctx_drop_mask,
            dist_scale=dist_scale,
        )
        if mask_sel is not None:
            return self.head(self.norm(h[mask_sel]))
        if query_pos is not None:
            batch_idx = torch.arange(h.shape[0], device=h.device)
            return self.head(self.norm(h[batch_idx, query_pos, query_target]))
        return self.head(self.norm(h))


def is_clade_axial_checkpoint(model_path: Path) -> bool:
    """Return True if sibling ``config.json`` declares ``arch == 'clade_axial'``."""
    cfg_path = Path(model_path).parent / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        return json.loads(cfg_path.read_text()).get("arch") == "clade_axial"
    except Exception:
        return False


def load_clade_axial(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[CladeAxialMSA, dict]:
    """Load a trained ``CladeAxialMSA`` checkpoint and its config dict."""
    cfg = json.loads((Path(ckpt_path).parent / "config.json").read_text())
    model = CladeAxialMSA(
        dim=int(cfg.get("dim", 512)),
        heads=int(cfg.get("heads", 8)),
        layers=int(cfg.get("layers", 8)),
        ffn=int(cfg.get("ffn", 1408)),
        cross_heads=cfg.get("cross_heads"),
        d_src=int(cfg.get("d_src", 192)),
        src_conv_blocks=int(cfg.get("src_conv_blocks", 2)),
        tgt_conv_blocks=int(cfg.get("tgt_conv_blocks", 1)),
        pool_heads=int(cfg.get("pool_heads", 4)),
        stats_dim=int(cfg.get("stats_dim", 0)),
        stats_dropout=0.0,
        multiscale_rope=bool(cfg.get("multiscale_rope", True)),
        own_clade_mask_mode=str(cfg.get("own_clade_mask_mode", "all_pos")),
        clade_evo_ctx=bool(cfg.get("clade_evo_ctx", True)),
        col_prior=float(cfg.get("col_prior", 0.25)),
        row_gate=bool(cfg.get("row_gate", True)),
        value_residual=bool(cfg.get("value_residual", True)),
        diff_cross=bool(cfg.get("diff_cross", True)),
    )
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval().to(device)
    return model, cfg

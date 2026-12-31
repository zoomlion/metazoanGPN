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
from metazoangpn.phylo.felsenstein import (
    DEFAULT_FELS_RATES,
    LEGACY_FELS_RATES,
    build_phylo_tree,
    felsenstein_for_targets,
    felsenstein_inside_outside,
    felsenstein_single_leaf,
    gather_target_felsenstein,
    pack_phylo_tree,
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


def upgma_merge_heights(pairwise: np.ndarray) -> np.ndarray:
    """Return the ``N-1`` sorted Lance-Williams UPGMA merge heights (pure NumPy, < 1 ms)."""
    pw = np.asarray(pairwise, dtype=np.float64)
    n = int(pw.shape[0])
    if n <= 1:
        return np.zeros(0, dtype=np.float64)
    pw = np.maximum(0.5 * (pw + pw.T), 0.0)
    np.fill_diagonal(pw, 0.0)
    dmat = pw.copy()
    np.fill_diagonal(dmat, np.inf)
    sizes = np.ones(n, dtype=np.float64)
    active = list(range(n))
    heights = np.empty(n - 1, dtype=np.float64)
    for step in range(n - 1):
        sub = dmat[np.ix_(active, active)]
        m = len(active)
        ai, aj = divmod(int(np.argmin(sub)), m)
        heights[step] = float(sub[ai, aj])
        ci, cj = active[ai], active[aj]
        si, sj = sizes[ci], sizes[cj]
        s_new = si + sj
        new_row = (si * dmat[ci] + sj * dmat[cj]) / s_new
        dmat[ci, :] = new_row
        dmat[:, ci] = new_row
        dmat[ci, ci] = np.inf
        sizes[ci] = s_new
        active.pop(aj)
    return heights


def build_clade_structures_auto_phys(
    pairwise: np.ndarray,
    *,
    min_thres: float = 0.05,
    max_thres: float = 0.40,
    n_levels: int = 4,
    min_clades: int = 4,
    shield_adj: np.ndarray | None = None,
    max_clade_size: int = 0,
    return_weights: bool = False,
) -> list[CladeStructure] | tuple[list[CladeStructure], list[float]]:
    """Build uniform equal-weight UPGMA clade partitions bounded by physical distance.

    Combines scale-invariant ratio compression (``90% -> 50%`` of species) with physical
    safety bounds ``[min_thres, max_thres]`` (default ``[0.05, 0.40]``):
      - Lower bound ``max(min_thres, h_90pct)`` (plus optional empirical ``shield_adj``)
        prevents both twin-species copy-leaks and singleton ``C ~= N`` wasted steps.
      - Upper bound ``min(max_thres, h_50pct)`` keeps ultra-deep trees (Gnathostomata,
        Hymenoptera) from over-merging past ``0.40`` while giving mid-depth trees
        (Amniota, Mammalia, Fabaceae, Poaceae, Brassicaceae) full ``90% -> 50%`` depth.
      - Distinct levels are sampled with **strictly uniform equal weights** (``1 / K``),
        eliminating shallow-level multiplicity pile-up.
    """
    pw = np.asarray(pairwise, dtype=np.float64)
    n = int(pw.shape[0])
    heights = upgma_merge_heights(pw)
    mt = max(0.0, float(min_thres))
    xt = max(mt, float(max_thres))
    use_shield = shield_adj is not None and bool(np.asarray(shield_adj, dtype=bool).any())

    def _make(h: float) -> CladeStructure:
        cs = build_clade_structure(pw, clade_thres=float(h), auto_ratio=0.0, max_clade_size=max_clade_size)
        if use_shield:
            cs_s = apply_sister_shield(cs, pw, shield_adj)  # type: ignore[arg-type]
            if cs_s.n_clades >= 2:
                return cs_s
        return cs

    if heights.size == 0 or n <= 1:
        out = [_make(mt)]
        return (out, [1.0]) if return_weights else out

    cs_min = _make(mt)
    cs_max = _make(xt)
    c_hi = max(min(min_clades, cs_min.n_clades), min(cs_min.n_clades, int(round(0.90 * n))))
    c_lo_floor = int(round(0.50 * min(n, cs_min.n_clades if cs_min.n_clades < int(round(0.70 * n)) else n)))
    c_lo = max(min(min_clades, cs_max.n_clades), max(cs_max.n_clades, c_lo_floor))
    if c_lo > c_hi:
        c_lo = c_hi

    k_pts = max(1, int(n_levels))
    target_ks = [int(round(x)) for x in np.linspace(c_hi, c_lo, num=k_pts)]
    out: list[CladeStructure] = []
    seen: set[tuple[int, ...]] = set()
    for tk in target_ks:
        if tk >= n:
            h = mt
        else:
            idx = max(0, min(n - tk - 1, heights.size - 1))
            h = max(mt, min(xt, float(heights[idx])))
        cs = _make(h)
        key = tuple(int(x) for x in cs.clade_id.tolist())
        if key not in seen:
            seen.add(key)
            out.append(cs)
    if not out:
        out = [cs_min]
    if return_weights:
        w = 1.0 / float(len(out))
        return out, [w] * len(out)
    return out


def apply_sister_shield(
    cs: CladeStructure,
    pairwise: np.ndarray,
    shield_adj: np.ndarray,
) -> CladeStructure:
    """Merge any clusters connected by an empirical sister-leak edge (``shield_adj``).

    Preserves exact unmodified physical branch lengths from ``pairwise`` in
    ``clade_dist``, ``in_clade_dist``, and ``in_clade_min_dist`` so FIRE and
    Felsenstein are untouched while guaranteeing zero cross-clade twin-species leaks.
    """
    n = cs.n_species
    adj = np.asarray(shield_adj, dtype=bool)
    if n <= 1 or adj.shape != (n, n):
        return cs
    sym = adj | adj.T
    np.fill_diagonal(sym, False)
    if not sym.any():
        return cs

    parent = list(range(cs.n_clades))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    cid_old = cs.clade_id
    xs, ys = np.nonzero(np.triu(sym, 1))
    merged_any = False
    for i, j in zip(xs.tolist(), ys.tolist()):
        ci, cj = int(cid_old[i]), int(cid_old[j])
        if _find(ci) != _find(cj):
            _union(ci, cj)
            merged_any = True
    if not merged_any:
        return cs

    pw = np.maximum(0.5 * (np.asarray(pairwise, dtype=np.float64) + np.asarray(pairwise, dtype=np.float64).T), 0.0)
    np.fill_diagonal(pw, 0.0)
    groups: dict[int, list[int]] = {}
    for sp in range(n):
        groups.setdefault(_find(int(cid_old[sp])), []).append(sp)
    clusters = sorted((sorted(v) for v in groups.values()), key=lambda c: c[0])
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
            sub_pw = pw[np.ix_(idx, idx)].copy()
            in_clade_dist[idx] = (sub_pw.sum(axis=1) / float(len(members) - 1)).astype(np.float32)
            np.fill_diagonal(sub_pw, np.inf)
            in_clade_min_dist[idx] = sub_pw.min(axis=1).astype(np.float32)
    return CladeStructure(
        n_species=n,
        n_clades=c_cnt,
        eff_thres=cs.eff_thres,
        clade_id=clade_id,
        in_clade_dist=in_clade_dist,
        in_clade_min_dist=in_clade_min_dist,
        clade_dist=clade_dist,
        clade_size=clade_size,
    )


def apply_sister_shield_to_list(
    cs_list: list[CladeStructure],
    probs: np.ndarray,
    pairwise: np.ndarray,
    shield_adj: np.ndarray,
) -> tuple[list[CladeStructure], np.ndarray]:
    """Apply ``apply_sister_shield`` to every tier, deduplicate, and return uniform weights."""
    del probs  # uniform equal weights prevent shallow-level multiplicity pile-up
    out: list[CladeStructure] = []
    seen: set[tuple[int, ...]] = set()
    for cs_i in cs_list:
        cs_s = apply_sister_shield(cs_i, pairwise, shield_adj)
        key = tuple(int(x) for x in cs_s.clade_id.tolist())
        if key not in seen:
            seen.add(key)
            out.append(cs_s)
    w_arr = np.full(len(out), 1.0 / max(len(out), 1), dtype=np.float64)
    return out, w_arr


def pack_clade_tensors(
    cs: CladeStructure,
    device: torch.device,
    *,
    tree_nwk_path: Path | None = None,
    species_names: list[str] | None = None,
    pairwise: np.ndarray | None = None,
    dist_scale: float = DEFAULT_DIST_SCALE,
    fels_rates: tuple[float, ...] | None = None,
) -> dict[str, object]:
    """Convert ``CladeStructure`` (+ optional phylogeny) into GPU tensors consumed by ``CladeAxial``."""
    cid = torch.from_numpy(cs.clade_id).to(device=device, dtype=torch.long)
    clade_onehot = F.one_hot(cid, num_classes=cs.n_clades).to(dtype=torch.float32)  # (N, C)
    out: dict[str, object] = {
        "clade_id": cid,
        "clade_onehot": clade_onehot,
        "in_clade_dist": torch.from_numpy(cs.in_clade_dist).to(device=device, dtype=torch.float32),
        "in_clade_min_dist": torch.from_numpy(cs.in_clade_min_dist).to(device=device, dtype=torch.float32),
        "clade_dist": torch.from_numpy(cs.clade_dist).to(device=device, dtype=torch.float32),
        "is_identity_clade": bool(cs.n_clades == cs.n_species and np.array_equal(cs.clade_id, np.arange(cs.n_species))),
    }
    if cs.n_species <= 1 or (tree_nwk_path is not None and species_names is not None) or pairwise is not None:
        rates_use = DEFAULT_FELS_RATES if fels_rates is None else tuple(float(r) for r in fels_rates)
        ptree = build_phylo_tree(
            cs.n_species,
            cs.clade_id,
            tree_nwk_path=tree_nwk_path,
            species_names=species_names,
            pairwise=pairwise,
            rates=rates_use,
        )
        out["phylo_pack"] = pack_phylo_tree(ptree, device, dist_scale=dist_scale)
    return out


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

    - ``fire_mode="log"`` (v6.1 default): pure multi-scale logarithmic basis
      ``[log1p(0.5*d), log1p(2*d), log1p(10*d), log1p(c*d)]`` with zero
      unbounded linear ``d`` term — smooth, monotonic, and extrapolation-safe
      across close primates (0.05), vertebrates (2.1), and deep insects (2.8+).
    - ``fire_mode="linear_log"`` (legacy v6 compat): ``[d, log1p(c*d)]``.
    """

    def __init__(
        self,
        in_extra: int,
        heads: int,
        hidden: int = 48,
        fire_mode: str = "log",
    ) -> None:
        super().__init__()
        self.heads = int(heads)
        assert fire_mode in ("log", "linear_log")
        self.fire_mode = fire_mode
        # Initialize softplus(c_raw) ~ 10.0 so log1p(10*d) resolves both d=0.05 and d=2.0
        self.c_raw = nn.Parameter(torch.full((1,), 10.0, dtype=torch.float32))
        n_dist = 4 if self.fire_mode == "log" else 2
        self.mlp = nn.Sequential(
            nn.Linear(n_dist + in_extra, hidden),
            nn.SiLU(),
            nn.Linear(hidden, heads),
        )

    def forward(
        self,
        dist: torch.Tensor,
        extra: torch.Tensor | None = None,
        dist_scale: float = DEFAULT_DIST_SCALE,
        *,
        precomp_d: torch.Tensor | None = None,
        precomp_log3: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``dist: (...,)`` -> ``(..., heads)``."""
        d = (dist.float() / float(dist_scale)).clamp(min=0.0) if precomp_d is None else precomp_d
        c = F.softplus(self.c_raw).clamp(min=1e-3)
        f_log = torch.log1p(c * d)
        if self.fire_mode == "log":
            if precomp_log3 is not None:
                feats = torch.cat([precomp_log3, f_log.unsqueeze(-1)], dim=-1)
            else:
                feats = torch.stack(
                    [torch.log1p(0.5 * d), torch.log1p(2.0 * d), torch.log1p(10.0 * d), f_log],
                    dim=-1,
                )
        else:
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

    def __init__(self, d_src: int, pool_heads: int = 4, fire_mode: str = "log") -> None:
        super().__init__()
        self.d_src = int(d_src)
        self.pool_heads = int(pool_heads)
        self.fire_mode = fire_mode
        self.head_dim = self.d_src // self.pool_heads
        assert self.d_src % self.pool_heads == 0, f"d_src ({d_src}) must divide pool_heads ({pool_heads})"
        self.score_proj = nn.Linear(self.d_src, self.pool_heads)
        self.val_proj = nn.Linear(self.d_src, self.d_src)
        self.in_clade_fire = ContinuousFIREBias(in_extra=1, heads=self.pool_heads, hidden=32, fire_mode=fire_mode)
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
        *,
        is_identity_clade: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(src_clade: (B,L,C,d_src), clade_present: (B,C), clade_has_base: (B,L,C))``."""
        b, l, n, d_src = src_h.shape
        c = clade_onehot.shape[1]
        h = self.pool_heads
        dh = self.head_dim

        # Distinguish window-present species from completely absent (all-gap) species
        sp_present = (source_ids != GAP).any(dim=1)  # (B, N) bool
        if is_identity_clade and c == n:
            # Exact singleton fast-path (e.g. Amniota50 at clade_thres=0.05 -> C==N):
            # attention weight per clade is identically 1.0 and clade_onehot == I_N.
            pooled = self.val_proj(src_h)
            if self.training:
                # Keep score_proj & in_clade_fire connected with 0.0 weight for DDP find_unused_parameters=False
                min_d0 = (in_clade_dist[:1] if in_clade_min_dist is None else in_clade_min_dist[:1]).float() / float(dist_scale)
                min_f0 = torch.log1p(10.0 * min_d0.clamp(min=0.0)) if self.fire_mode == "log" else min_d0
                dummy = self.score_proj(src_h[:1, :1, :1]).sum() + self.in_clade_fire(
                    in_clade_dist[:1], extra=min_f0.unsqueeze(-1), dist_scale=dist_scale,
                ).sum()
                pooled = pooled + (0.0 * dummy).to(pooled.dtype)
            clade_present = sp_present
            pres_frac = sp_present.to(torch.float32)[:, None, :].expand(b, l, n)
            ng_bool = (source_ids != GAP) & sp_present[:, None, :]
            ng_frac = ng_bool.to(torch.float32)
            acgt_frac = (((source_ids >= 1) & (source_ids <= 4)) & sp_present[:, None, :]).to(torch.float32)
            obs_feat = torch.stack([pres_frac, ng_frac, acgt_frac], dim=-1).to(pooled.dtype)
            return self.norm(pooled + self.obs_proj(obs_feat)), clade_present, ng_bool

        sp_pres_f = sp_present.to(torch.float32)
        c_pres_cnt = torch.matmul(sp_pres_f, clade_onehot)  # (B, C)
        clade_present = c_pres_cnt > 0.5  # (B, C) bool
        # Active member: present in window, OR entire clade is absent (fallback so clade isn't all -inf)
        clade_has_pres = clade_present.gather(1, clade_id.unsqueeze(0).expand(b, n))  # (B, N)
        sp_active = sp_present | (~clade_has_pres)  # (B, N) bool

        # Safe 3D single-column GAP masking:
        # Exclude local indel GAPs from pooling whenever >=1 clade member has a non-gap base
        # at column l; if all members of clade c are GAP at column l, fall back to sp_active
        # (guaranteed >=1 active member per (b, l, c) -> zero -inf/0-div NaN risk in bf16).
        non_gap = (source_ids != GAP) & sp_present[:, None, :]  # (B, L, N) bool
        non_gap_f = non_gap.to(torch.float32)
        c_ng_cnt = torch.matmul(non_gap_f, clade_onehot)  # (B, L, C)
        clade_col_has_ng = (c_ng_cnt > 0.5).gather(2, clade_id.view(1, 1, n).expand(b, l, n))  # (B, L, N)
        col_active = torch.where(clade_col_has_ng, non_gap, sp_active[:, None, :])  # (B, L, N) bool

        # Per-species attention score with sub-clade redundancy weighting (mean + nearest-sister dist)
        s_scores = self.score_proj(src_h)
        min_d = (in_clade_dist if in_clade_min_dist is None else in_clade_min_dist).float() / float(dist_scale)
        min_d_feat = torch.log1p(10.0 * min_d.clamp(min=0.0)) if self.fire_mode == "log" else min_d
        t_bias = self.in_clade_fire(in_clade_dist, extra=min_d_feat.unsqueeze(-1), dist_scale=dist_scale)  # (N, h)
        logits = (s_scores + t_bias[None, None, :, :]).float()
        logits = logits.masked_fill(~col_active.unsqueeze(-1), -1e9)

        # Clade-segmented softmax over N -> C using O(B*L*N*h) scatter_reduce
        idx_exp = clade_id.view(1, 1, n, 1).expand(b, l, n, h)
        c_max = torch.full((b, l, c, h), float("-inf"), dtype=torch.float32, device=src_h.device)
        c_max.scatter_reduce_(2, idx_exp, logits, reduce="amax", include_self=False)
        w = torch.exp(logits - c_max.gather(2, idx_exp)) * col_active.unsqueeze(-1).to(torch.float32)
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
        obs_acgt = (((source_ids >= 1) & (source_ids <= 4)) & sp_present[:, None, :]).to(torch.float32)
        ng_frac = c_ng_cnt / pres_denom
        acgt_frac = torch.matmul(obs_acgt, clade_onehot) / pres_denom
        obs_feat = torch.stack([pres_frac, ng_frac, acgt_frac], dim=-1).to(pooled.dtype)  # (B, L, C, 3)
        clade_has_base = ng_frac > 0.0  # (B, L, C) bool
        return self.norm(pooled + self.obs_proj(obs_feat)), clade_present, clade_has_base


class CladeRowBlock(nn.Module):
    """Lightweight O(C) ungapped RoPE co-evolution Transformer layer over pooled clades ``src_clade``.

    Runs strictly *within* each clade independently along sequence axis ``L``
    (zero cross-clade communication -> 0 own-clade leakage; exact gap-insertion
    invariance via per-clade ungapped ``cumsum`` positions and key masks).
    """

    def __init__(self, d_src: int, heads: int | None = None, ffn: int | None = None, multiscale_rope: bool = True) -> None:
        super().__init__()
        self.d_src = int(d_src)
        if heads is None:
            if self.d_src >= 64 and self.d_src % 64 == 0:
                heads = self.d_src // 64
            elif self.d_src >= 16 and self.d_src % 16 == 0:
                heads = self.d_src // 16
            else:
                heads = 1
        self.heads = int(heads)
        self.head_dim = self.d_src // self.heads
        assert self.d_src % self.heads == 0 and self.head_dim % 2 == 0
        if ffn is None:
            ffn = max(64, int(round((self.d_src * 8.0 / 3.0) / 64.0) * 64))
        self.row_norm = nn.LayerNorm(self.d_src)
        self.qkvg = nn.Linear(self.d_src, self.d_src * 4)
        with torch.no_grad():
            self.qkvg.weight[self.d_src * 3 :].zero_()
            self.qkvg.bias[self.d_src * 3 :].fill_(1.0)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out = nn.Linear(self.d_src, self.d_src)
        self.rope = RoPE(self.head_dim, heads=self.heads, multiscale=multiscale_rope)
        self.ffn_norm = nn.LayerNorm(self.d_src)
        self.ffn = SwiGLU(self.d_src, int(ffn))

    def forward(
        self,
        x_bcld: torch.Tensor,   # (B*C, L, d_src)
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_mask: torch.Tensor,
    ) -> torch.Tensor:
        bc, l, d = x_bcld.shape
        h_in = self.row_norm(x_bcld)
        qkv, g_raw = self.qkvg(h_in).split([d * 3, d], dim=-1)
        q, k, v = qkv.view(bc, l, 3, self.heads, self.head_dim).unbind(2)
        q = self.q_norm(q.contiguous()).transpose(1, 2)
        k = self.k_norm(k.contiguous()).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = self.rope(q, k, cos=cos, sin=sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        out = out.transpose(1, 2).reshape(bc, l, d) * torch.sigmoid(g_raw)
        x = x_bcld + self.out(out)
        return x + self.ffn(self.ffn_norm(x))


def hollow_ungapped_flank_sum(
    val_btlk: torch.Tensor,     # (BT, L, K) float32, 0 on GAP positions
    perm_bt: torch.Tensor | None,      # (BT, L) long, or None if target is gap-free
    ug_valid_bt: torch.Tensor | None,  # (BT, L) bool
    flank_radius: int = 10,
) -> torch.Tensor:
    """Hollow ``±flank_radius`` sum strictly on ungapped target bases, scattered back to MSA cols."""
    bt, l, k_ch = val_btlk.shape
    r = int(flank_radius)
    win = 2 * r + 1
    if perm_bt is None or ug_valid_bt is None:
        v_flat = val_btlk.transpose(1, 2).reshape(bt * k_ch, 1, l)
        f_ug = (
            float(win) * F.avg_pool1d(v_flat, kernel_size=win, stride=1, padding=r, count_include_pad=True)
            - v_flat
        ).clamp(min=0.0)
        return f_ug.view(bt, k_ch, l).transpose(1, 2).contiguous()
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


@torch.no_grad()
def compute_clade_base_summary(
    source_ids: torch.Tensor,    # (B, L, N)
    clade_onehot: torch.Tensor,  # (N, C)
    *,
    is_identity_clade: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute ``(c_base_prob: (B,L,4,C), c_has_obs: (B,L,C))`` once per source window."""
    s_obs = ((source_ids >= 1) & (source_ids <= 4)).to(torch.float32)  # (B, L, N)
    s_oh = F.one_hot(source_ids.clamp(0, 5), num_classes=6)[..., 1:5].to(torch.float32)  # (B, L, N, 4)
    if is_identity_clade and clade_onehot.shape[0] == clade_onehot.shape[1]:
        return (s_oh * s_obs.unsqueeze(-1)).permute(0, 1, 3, 2).contiguous(), s_obs
    oh_f = clade_onehot.to(torch.float32)  # (N, C)
    c_base_cnt = torch.matmul(s_oh.permute(0, 1, 3, 2), oh_f)  # (B, L, 4, C)
    c_obs_cnt = torch.matmul(s_obs, oh_f)                      # (B, L, C)
    c_base_prob = c_base_cnt / c_obs_cnt.clamp(min=1.0).unsqueeze(2)  # (B, L, 4, C)
    c_has_obs = (c_obs_cnt > 0.0).to(torch.float32)            # (B, L, C)
    return c_base_prob, c_has_obs


@torch.no_grad()
def build_target_clade_local_homology(
    target_ids: torch.Tensor,    # (B, L, T)
    source_ids: torch.Tensor | None,    # (B, L, N) or None if c_base_prob/c_has_obs provided
    clade_onehot: torch.Tensor,  # (N, C)
    target_mask_pos: torch.Tensor | None = None,  # (B, L, T) bool
    flank_radius: int = 10,
    perm_bt: torch.Tensor | None = None,
    ug_valid_bt: torch.Tensor | None = None,
    c_base_prob: torch.Tensor | None = None,  # optional cached (B_src, L, 4, C)
    c_has_obs: torch.Tensor | None = None,    # optional cached (B_src, L, C)
    *,
    is_identity_clade: bool = False,
    target_gap_free: bool = False,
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

    if not target_gap_free and (perm_bt is None or ug_valid_bt is None):
        valid_btl = (target_ids.permute(0, 2, 1).reshape(bt, l) != GAP)
        perm_bt, ug_valid_bt = compute_ungapped_perm(valid_btl)

    t_obs_b = (target_ids >= 1) & (target_ids <= 4)
    if target_mask_pos is not None:
        t_obs_b = t_obs_b & (~target_mask_pos.bool())
    t_obs = t_obs_b.to(torch.float32)  # (B, L, T)
    t_oh = F.one_hot(target_ids.clamp(0, 5), num_classes=6)[..., 1:5].to(torch.float32) * t_obs.unsqueeze(-1)

    if c_base_prob is None or c_has_obs is None:
        assert source_ids is not None
        c_base_prob, c_has_obs = compute_clade_base_summary(
            source_ids, clade_onehot, is_identity_clade=is_identity_clade,
        )

    # Support zero-copy broadcast when source_cache has B_src=1 and target has B_mut>1 (Jacobian maps!)
    if c_base_prob.shape[0] == 1 and b > 1:
        c_base_prob = c_base_prob.expand(b, -1, -1, -1)
        c_has_obs = c_has_obs.expand(b, -1, -1)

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


@torch.no_grad()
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
    version: int = 2,
    target_gap_free: bool = False,
) -> torch.Tensor:
    """Clade-balanced, gap-invariant, outgroup-addition-invariant evolutionary profile.

    - ``version=1`` (legacy v6, 9 dims): ``[p4_unif(4), ent_unif, rel_cov, tree_cov, self_agree, flank_agree]``.
    - ``version=2`` (v6.1, 17 dims): appends branch-length-weighted ``[p4_dist(4), ent_dist]``
      plus absolute phylogenetic depth ``[log1p(d_obs), log1p(c_eff), log1p(max_d_obs)]``.
      All 17 features are strictly 0-leak and bit-exact invariant to adding unaligned outgroups
      or inserting arbitrary MSA gap columns.
    """
    b, l, t = target_ids.shape
    bt = b * t
    if not target_gap_free and (perm_bt is None or ug_valid_bt is None):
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
    aw_tc = allow_f * d_norm  # (B, T, C)
    aw_bct = aw_tc.transpose(1, 2)  # (B, C, T)
    d_obs = torch.matmul(c_has_acgt, aw_bct).unsqueeze(-1)  # (B, L, T, 1)
    d_avail = aw_tc.sum(dim=-1)[:, None, :, None].expand(b, l, t, 1)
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

    if int(version) <= 1:
        ctx_blt = torch.cat([p4, col_entropy, rel_cov, tree_cov, self_agree, flank_agree], dim=-1)  # (B, L, T, 9)
        return ctx_blt.permute(0, 2, 1, 3).contiguous()  # (B, T, L, 9)

    # v2 additions: phylogenetic-distance-weighted allele profile + absolute evolutionary depth
    d_base_cnt = torch.matmul(c_base_prob, aw_bct[:, None, :, :]).permute(0, 1, 3, 2)  # (B, L, T, 4)
    if col_prior > 0.0:
        p4_dist = (d_base_cnt + float(col_prior)) / (d_obs + 4.0 * float(col_prior))
    else:
        p4_dist = d_base_cnt / d_obs.clamp(min=1.0)
    ent_dist = -(p4_dist * p4_dist.clamp(min=1e-9).log()).sum(dim=-1, keepdim=True) / math.log(4.0)

    log_d_obs = torch.log1p(d_obs)
    log_c_eff = torch.log1p(c_eff)
    max_d_obs = (c_has_acgt[:, :, None, :] * aw_tc[:, None, :, :]).amax(dim=-1, keepdim=True)
    log_max_d_obs = torch.log1p(max_d_obs)

    ctx_blt = torch.cat(
        [
            p4, col_entropy, rel_cov, tree_cov, self_agree, flank_agree,
            p4_dist, ent_dist, log_d_obs, log_c_eff, log_max_d_obs,
        ],
        dim=-1,
    )  # (B, L, T, 17)
    return ctx_blt.permute(0, 2, 1, 3).contiguous()  # (B, T, L, 17)


@torch.no_grad()
def build_felsenstein_evo_ctx(
    target_ids: torch.Tensor,          # (B, L, T)
    source_ids: torch.Tensor | None,   # (B, L, N) or None if precomputed fels_* passed
    target_species: torch.Tensor,      # (B, T)
    phylo_pack: dict[str, object],
    *,
    target_mask_pos: torch.Tensor,     # (B, L, T) bool
    clade_id: torch.Tensor | None = None,
    msa_drop_mask: torch.Tensor | None = None,
    evo_ctx_drop_mask: torch.Tensor | None = None,
    flank_radius: int = 10,
    perm_bt: torch.Tensor | None = None,
    ug_valid_bt: torch.Tensor | None = None,
    cached_fels: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    target_gap_free: bool = False,
    return_residual: bool = False,
    version: int = 3,
) -> torch.Tensor | tuple:
    """Exact Felsenstein multi-rate evolutionary profile (``K + 7 = 15`` dims for ``K = 8``):
    ``[log_p4_feat(4), rate_post(K), log_l_tree(1), self_agree(1), flank_agree(1)]``.
    """
    del version  # canonical 15-dim (K+7) Felsenstein profile
    b, l, t = target_ids.shape
    bt = b * t
    device = target_ids.device
    if not target_gap_free and (perm_bt is None or ug_valid_bt is None):
        valid_btl = (target_ids.permute(0, 2, 1).reshape(bt, l) != GAP)
        perm_bt, ug_valid_bt = compute_ungapped_perm(valid_btl)

    drop_b: torch.Tensor | None = None
    if msa_drop_mask is not None:
        drop_b = msa_drop_mask.to(device=device, dtype=torch.bool)
    if evo_ctx_drop_mask is not None:
        ed = evo_ctx_drop_mask.to(device=device, dtype=torch.bool)
        drop_b = ed if drop_b is None else (drop_b | ed)

    if cached_fels is not None:
        logL_t, len_t, obs_t = cached_fels
    else:
        assert source_ids is not None
        # When return_residual=True (training with fels_lrt weighting), compute the
        # outgroup-only Felsenstein quantities BEFORE applying drop_b so evo_ctx_drop
        # (CladeCrossAttention) and msa_drop (N=1) retain real 0.25x..16x loss weighting
        # while ALL model inputs/residuals (evo_ctx, z_fels, m_obs, obs_t) are strictly
        # masked out below (zero leak into the forward pass).
        fels_drop = None if return_residual else drop_b
        logL_t, len_t, obs_t = felsenstein_for_targets(
            source_ids, target_species, phylo_pack, clade_id=clade_id, msa_drop_mask=fels_drop,
        )

    # Compute Felsenstein marginals on the (possibly unexpanded B_src=1) tensor BEFORE expanding to B_mut!
    k_rates = logL_t.shape[3]
    logL_mix = torch.logsumexp(logL_t, dim=3) - math.log(float(k_rates))  # (B_src, L, T, 4)
    log_p4 = F.log_softmax(logL_mix, dim=-1)                              # (B_src, L, T, 4)
    p4_fels = torch.exp(log_p4)                                           # (B_src, L, T, 4)
    log_p4_feat = log_p4.clamp(min=-15.0, max=0.0) / 10.0
    if return_residual:
        log_p4_res = log_p4.clamp(min=-25.0, max=0.0)
        z_fels = log_p4_res - log_p4_res.mean(dim=-1, keepdim=True)  # (B_src, L, T, 4)
    else:
        z_fels = None

    site_logL_k = torch.logsumexp(logL_t, dim=-1) - math.log(4.0)         # (B_src, L, T, K)
    rate_post = F.softmax(site_logL_k, dim=-1)                            # (B_src, L, T, K)
    log_l_tree = torch.log1p(len_t.clamp(min=0.0)).unsqueeze(-1)          # (B_src, L, T, 1)
    fels_lrt: torch.Tensor | None = None
    if return_residual:
        r_neut_idx = int(phylo_pack.get("r_neut_idx", max(k_rates - 2, 0)))
        r_neut_idx = max(0, min(r_neut_idx, k_rates - 1))
        # Exact outgroup-only one-sided phyloP-equivalent LRT: 2 * max_{r<=1}(logL(r) - logL(r=1)) >= 0
        fels_lrt = (
            2.0 * (site_logL_k[..., : r_neut_idx + 1].amax(dim=-1) - site_logL_k[..., r_neut_idx])
        ).clamp(min=0.0) * obs_t.to(site_logL_k.dtype)  # (B_src, L, T), exact 0.0 when no outgroup obs

    if log_p4_feat.shape[0] == 1 and b > 1:
        log_p4_feat = log_p4_feat.expand(b, -1, -1, -1)
        p4_fels = p4_fels.expand(b, -1, -1, -1)
        rate_post = rate_post.expand(b, -1, -1, -1)
        log_l_tree = log_l_tree.expand(b, -1, -1, -1)
        obs_t = obs_t.expand(b, -1, -1)
        if z_fels is not None:
            z_fels = z_fels.expand(b, -1, -1, -1)
        if fels_lrt is not None:
            fels_lrt = fels_lrt.expand(b, -1, -1)

    if drop_b is not None and (cached_fels is not None or return_residual):
        keep = (~drop_b)[:, None, None]
        keep4 = keep.unsqueeze(-1)
        log_p4_feat = torch.where(keep4, log_p4_feat, torch.full_like(log_p4_feat, -math.log(4.0) / 10.0))
        p4_fels = torch.where(keep4, p4_fels, torch.full_like(p4_fels, 0.25))
        rate_post = torch.where(keep4, rate_post, torch.full_like(rate_post, 1.0 / float(k_rates)))
        log_l_tree = torch.where(keep4, log_l_tree, torch.zeros_like(log_l_tree))
        if z_fels is not None:
            z_fels = torch.where(keep4, z_fels, torch.zeros_like(z_fels))
        if fels_lrt is not None and cached_fels is not None:
            fels_lrt = torch.where(keep, fels_lrt, torch.zeros_like(fels_lrt))
        obs_t = obs_t & keep

    # Local ungapped target consistency (self_agree + hollow +-10 bp flank_agree)
    has_obs_f = obs_t.to(torch.float32).unsqueeze(-1)  # (B, L, T, 1)
    t_unmasked = (((target_ids >= 1) & (target_ids <= 4)) & (~target_mask_pos.bool())).to(torch.float32)
    t_oh = F.one_hot(target_ids.clamp(0, 5), num_classes=6)[..., 1:5].to(torch.float32) * t_unmasked.unsqueeze(-1)
    self_agree = (p4_fels * t_oh).sum(dim=-1, keepdim=True) * has_obs_f

    sa_valid = (t_unmasked * has_obs_f.squeeze(-1)).permute(0, 2, 1).reshape(bt, l, 1)
    sa_val = (self_agree.squeeze(-1).permute(0, 2, 1).reshape(bt, l, 1)) * sa_valid
    fa_sum = hollow_ungapped_flank_sum(sa_val, perm_bt, ug_valid_bt, flank_radius=flank_radius)
    fa_cnt = hollow_ungapped_flank_sum(sa_valid, perm_bt, ug_valid_bt, flank_radius=flank_radius)
    flank_agree = (fa_sum / fa_cnt.clamp(min=1.0)).view(b, t, l, 1).permute(0, 2, 1, 3)

    ctx_blt = torch.cat([log_p4_feat, rate_post, log_l_tree, self_agree, flank_agree], dim=-1)  # (B, L, T, K+7)
    ctx_btl = ctx_blt.permute(0, 2, 1, 3).contiguous()
    if return_residual:
        assert z_fels is not None and fels_lrt is not None
        m_obs = has_obs_f
        if drop_b is not None:
            m_obs = m_obs * (~drop_b).to(torch.float32)[:, None, None, None]
        return ctx_btl, z_fels, m_obs, fels_lrt
    return ctx_btl


class NeutralLocalHead(nn.Module):
    """Built-in reference-free 7-mer neutral mutability predictor (~0.075M params).

    Predicts the center base strictly from the target's **hollow** ungapped
    ``[-3, -2, -1, +1, +2, +3]`` flanking bases plus species genomic stats
    (e.g. GC, CpG O/E, dinucleotide background).  Because the center token is
    architecturally excluded from the receptive field:
      1) Leakage is mathematically impossible (even when fed unmasked target DNA
         during training so all 6 neighbors match single-site VEP inference);
      2) Disjoint parameters ensure zero gradient interference with the main
         evolutionary backbone;
      3) Supervised strictly on high-entropy (putatively neutral) MSA columns,
         it learns pure species-adaptive local mutability (e.g. vertebrate CpG
         deamination vs Drosophila zero-CpG-depletion) without coding/splice
         pathogenicity contamination, enabling single-pass reference-free cLLR:
         ``cLLR = LLR_main - alpha * LLR_neutral``.
    """

    OFFSETS = (-3, -2, -1, 1, 2, 3)

    def __init__(
        self,
        stats_dim: int = 0,
        emb_dim: int = 24,
        hidden: int = 256,
        stats_dropout: float = 0.10,
        use_window_comp: bool = True,
    ) -> None:
        super().__init__()
        self.stats_dim = int(stats_dim)
        self.emb_dim = int(emb_dim)
        self.stats_dropout = float(stats_dropout)
        self.use_window_comp = bool(use_window_comp)
        self.embed = nn.Embedding(VOCAB, self.emb_dim)
        comp_dim = 2 if self.use_window_comp else 0
        in_dim = len(self.OFFSETS) * self.emb_dim + comp_dim + self.stats_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, VOCAB),
        )

    def forward(
        self,
        seq_ids: torch.Tensor,          # (B, L, T) target DNA (unmasked or center-masked; center is never read)
        target_stats: torch.Tensor | None = None,  # (B, T, stats_dim)
        *,
        perm_bt: torch.Tensor | None = None,
        ug_valid_bt: torch.Tensor | None = None,
        target_gap_free: bool = False,
    ) -> torch.Tensor:
        """Return ``(B, L, T, VOCAB)`` local neutral mutation logits."""
        b, l, t = seq_ids.shape
        bt = b * t
        device = seq_ids.device

        tok_btl = seq_ids.permute(0, 2, 1).contiguous().reshape(bt, l)  # (BT, L)
        pad = 3
        if target_gap_free:
            tok_ug = tok_btl
            tok_pad = F.pad(tok_ug, (pad, pad), value=GAP)  # (BT, L + 6)
        else:
            valid_btl = tok_btl != GAP
            if perm_bt is None or ug_valid_bt is None:
                perm_bt, ug_valid_bt = compute_ungapped_perm(valid_btl)
            tok_ug = torch.where(ug_valid_bt, tok_btl.gather(1, perm_bt), torch.zeros_like(tok_btl))  # (BT, L)
            tok_pad = F.pad(tok_ug, (pad, pad), value=GAP)  # (BT, L + 6)

        # Gather the 6 strictly hollow flanking positions [-3, -2, -1, +1, +2, +3]
        flank_toks = torch.stack(
            [tok_pad[:, pad + off : pad + off + l] for off in self.OFFSETS],
            dim=-1,
        )  # (BT, L, 6)
        feats = self.embed(flank_toks).reshape(bt, l, len(self.OFFSETS) * self.emb_dim)
        if self.use_window_comp:
            # Strictly hollow ungapped window GC% and CpG O/E (distinguishes methylated DNA vs CpG islands; 0 center leak)
            with torch.no_grad():
                is_acgt = ((tok_ug >= 1) & (tok_ug <= 4)).to(torch.float32)
                is_c = (tok_ug == 2).to(torch.float32)
                is_g = (tok_ug == 3).to(torch.float32)
                n_other = (is_acgt.sum(dim=1, keepdim=True) - is_acgt).clamp(min=1.0)
                c_other = is_c.sum(dim=1, keepdim=True) - is_c
                g_other = is_g.sum(dim=1, keepdim=True) - is_g
                local_gc = (c_other + g_other) / n_other

                pair_valid = is_acgt[:, :-1] * is_acgt[:, 1:]
                pair_cpg = is_c[:, :-1] * is_g[:, 1:]
                touch_valid = F.pad(pair_valid, (1, 0), value=0.0) + F.pad(pair_valid, (0, 1), value=0.0)
                touch_cpg = F.pad(pair_cpg, (1, 0), value=0.0) + F.pad(pair_cpg, (0, 1), value=0.0)
                n_pair_other = (pair_valid.sum(dim=1, keepdim=True) - touch_valid).clamp(min=1.0)
                cpg_obs = (pair_cpg.sum(dim=1, keepdim=True) - touch_cpg) / n_pair_other
                exp_cpg = ((c_other / n_other) * (g_other / n_other)).clamp(min=0.01)
                local_cpg_oe = (cpg_obs / exp_cpg).clamp(min=0.0, max=2.5)
                w_comp = torch.stack([local_gc, local_cpg_oe], dim=-1)  # (BT, L, 2)
            feats = torch.cat([feats, w_comp.to(feats.dtype)], dim=-1)
        if self.stats_dim > 0:
            if target_stats is not None:
                st = target_stats.to(device=device, dtype=feats.dtype).reshape(bt, 1, self.stats_dim)
                if self.training and self.stats_dropout > 0.0:
                    keep = (torch.rand((bt, 1, 1), device=device) >= self.stats_dropout).to(st.dtype)
                    st = st * keep
            else:
                st = torch.zeros((bt, 1, self.stats_dim), device=device, dtype=feats.dtype)
            feats = torch.cat([feats, st.expand(bt, l, self.stats_dim)], dim=-1)

        if target_gap_free:
            logits_rec = self.net(feats)
        else:
            assert perm_bt is not None and ug_valid_bt is not None
            logits_ug = self.net(feats) * ug_valid_bt.unsqueeze(-1).to(feats.dtype)  # (BT, L, VOCAB)
            logits_rec = torch.zeros_like(logits_ug)
            logits_rec.scatter_(1, perm_bt.unsqueeze(-1).expand(-1, -1, VOCAB), logits_ug)
        return logits_rec.view(b, t, l, VOCAB).permute(0, 2, 1, 3).contiguous()  # (B, L, T, VOCAB)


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
        key_mask: torch.Tensor | None,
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


@torch.no_grad()
def compute_clade_outgroup_quality(
    c_base_prob: torch.Tensor,         # (B_src or B, L, 4, C) float32
    c_has_obs: torch.Tensor,           # (B_src or B, L, C) float32
    allow_tc: torch.Tensor,            # (B, T, C) bool
) -> torch.Tensor:
    """Strictly target-free per-clade quality ``(B, T, C, 2)`` = ``[clade_win_cov, clade_outgroup_agree]``."""
    b_t = allow_tc.shape[0]
    if c_base_prob.shape[0] == 1 and b_t > 1:
        c_base_prob = c_base_prob.expand(b_t, -1, -1, -1)
        c_has_obs = c_has_obs.expand(b_t, -1, -1)
    allow_f = allow_tc.to(torch.float32)               # (B, T, C)
    allow_bct = allow_f.transpose(1, 2)                # (B, C, T)

    out_col_cnt = torch.matmul(c_has_obs, allow_bct)   # (B, L, T)
    active_cols = (out_col_cnt > 0.5).to(torch.float32).sum(dim=1).clamp(min=1.0)  # (B, T)
    c_obs_win = c_has_obs.sum(dim=1)                   # (B, C)
    win_cov = (c_obs_win[:, None, :] / active_cols.unsqueeze(-1)).clamp(0.0, 1.0) * allow_f

    tot_base = torch.matmul(c_base_prob, allow_bct[:, None, :, :])  # (B, L, 4, T)
    dot_tc = torch.matmul(tot_base.transpose(-1, -2), c_base_prob)  # (B, L, T, C)
    self_dot = (c_base_prob * c_base_prob).sum(dim=2)               # (B, L, C)
    num = (dot_tc - self_dot[:, :, None, :] * allow_f[:, None, :, :]).clamp(min=0.0)
    n_other = (out_col_cnt.unsqueeze(-1) - c_has_obs[:, :, None, :] * allow_f[:, None, :, :]).clamp(min=0.0)
    valid_site = (c_has_obs[:, :, None, :] > 0.5) & (n_other > 0.5) & (allow_tc[:, None, :, :])
    site_agree = torch.where(valid_site, num / n_other.clamp(min=1.0), torch.zeros_like(num))
    n_valid_win = valid_site.to(torch.float32).sum(dim=1)           # (B, T, C)
    agree_raw = site_agree.sum(dim=1) / n_valid_win.clamp(min=1.0)
    clade_agree = torch.where(n_valid_win >= 4.0, agree_raw, torch.full_like(agree_raw, 0.5)) * allow_f
    return torch.stack([win_cov, clade_agree], dim=-1)              # (B, T, C, 2)


@torch.no_grad()
def build_v9_felsenstein_features(
    target_ids: torch.Tensor,          # (B, L, T)
    source_ids: torch.Tensor | None,   # (B, L, N)
    target_species: torch.Tensor,      # (B, T)
    phylo_pack: dict[str, object],
    *,
    target_mask_pos: torch.Tensor,     # (B, L, T) bool
    clade_id: torch.Tensor,
    clade_onehot: torch.Tensor,
    clade_dist: torch.Tensor,
    dist_scale: float = DEFAULT_DIST_SCALE,
    msa_drop_mask: torch.Tensor | None = None,
    evo_ctx_drop_mask: torch.Tensor | None = None,
    flank_radius: int = 10,
    perm_bt: torch.Tensor | None = None,
    ug_valid_bt: torch.Tensor | None = None,
    cached_fels: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    c_base_prob: torch.Tensor | None = None,
    c_has_obs: torch.Tensor | None = None,
    is_identity_clade: bool = False,
    target_gap_free: bool = False,
    rich_evo_ctx: bool = True,
    syntax_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build causally split Stage-1 (base-agnostic ``rate_ctx_9``) & Stage-2 (``phylo_base_ctx_13``) features.

    Returns ``(rate_ctx_9, phylo_base_ctx, z_fels, logL_rel, m_obs, fels_lrt)`` where:
      - ``rate_ctx_9``: ``(B, T, L, K+1)`` = ``[rate_post(K), log_l_tree(1)]`` (Stage 1 ONLY; 0 outgroup A/C/G/T!)
      - ``phylo_base_ctx``: ``(B, T, L, 13 or 6)`` = ``[log_p4_feat(4), self_agree(1), flank_agree(1),
        tree_cov, rel_cov, log_max_d_obs, ent_shal, ent_deep, agree_sd, log_cov_deep]`` (Stage 2 ONLY!)
      - ``z_fels``: ``(B, L, T, 4)`` uniform-rate Felsenstein log-odds
      - ``logL_rel``: ``(B, L, T, K, 4)`` stabilized per-rate Felsenstein log-likelihoods for PhyloBayes
      - ``m_obs``: ``(B, L, T, 1)`` outgroup observation mask
      - ``fels_lrt``: ``(B, L, T)`` outgroup-only LRT
    """
    b, l, t = target_ids.shape
    bt = b * t
    device = target_ids.device

    if cached_fels is not None:
        logL_t, len_t, obs_t = cached_fels
    else:
        assert source_ids is not None
        logL_t, len_t, obs_t = felsenstein_for_targets(
            source_ids, target_species, phylo_pack, clade_id=clade_id, msa_drop_mask=None,
        )

    k_rates = int(logL_t.shape[3])
    logL_rel = (logL_t - logL_t.amax(dim=(-2, -1), keepdim=True)).clamp(min=-35.0, max=0.0)
    logL_mix = torch.logsumexp(logL_t, dim=3) - math.log(float(k_rates))
    log_p4 = F.log_softmax(logL_mix, dim=-1)
    p4_fels = torch.exp(log_p4)
    log_p4_feat = log_p4.clamp(min=-15.0, max=0.0) / 10.0
    log_p4_res = log_p4.clamp(min=-25.0, max=0.0)
    z_fels = log_p4_res - log_p4_res.mean(dim=-1, keepdim=True)

    site_logL_k = torch.logsumexp(logL_t, dim=-1) - math.log(4.0)
    rate_post = F.softmax(site_logL_k, dim=-1)
    log_l_tree = torch.log1p(len_t.clamp(min=0.0)).unsqueeze(-1)

    r_neut_idx = int(phylo_pack.get("r_neut_idx", max(k_rates - 2, 0)))
    r_neut_idx = max(0, min(r_neut_idx, k_rates - 1))
    fels_lrt = (
        2.0 * (site_logL_k[..., : r_neut_idx + 1].amax(dim=-1) - site_logL_k[..., r_neut_idx])
    ).clamp(min=0.0) * obs_t.to(site_logL_k.dtype)

    if rate_post.shape[0] == 1 and b > 1:
        log_p4_feat = log_p4_feat.expand(b, -1, -1, -1)
        p4_fels = p4_fels.expand(b, -1, -1, -1)
        rate_post = rate_post.expand(b, -1, -1, -1)
        log_l_tree = log_l_tree.expand(b, -1, -1, -1)
        obs_t = obs_t.expand(b, -1, -1)
        z_fels = z_fels.expand(b, -1, -1, -1)
        logL_rel = logL_rel.expand(b, -1, -1, -1, -1)
        fels_lrt = fels_lrt.expand(b, -1, -1)
        len_t = len_t.expand(b, -1, -1)

    # Mask Stage-1 rate_ctx_9 ONLY on msa_drop_mask (true N=1 single-sequence mode)
    rate_post_seq = rate_post
    log_l_tree_seq = log_l_tree
    if msa_drop_mask is not None:
        keep_msa = (~msa_drop_mask.to(device=device, dtype=torch.bool))[:, None, None, None]
        rate_post_seq = torch.where(keep_msa, rate_post_seq, torch.full_like(rate_post_seq, 1.0 / float(k_rates)))
        log_l_tree_seq = torch.where(keep_msa, log_l_tree_seq, torch.zeros_like(log_l_tree_seq))
    rate_ctx_9 = torch.cat([rate_post_seq, log_l_tree_seq], dim=-1).permute(0, 2, 1, 3).contiguous()
    m_obs = obs_t.to(torch.float32).unsqueeze(-1)

    if syntax_only:
        return rate_ctx_9, None, z_fels, logL_rel, m_obs, fels_lrt

    # Mask Stage-2 outgroup base features on (msa_drop_mask | evo_ctx_drop_mask)
    drop_evo: torch.Tensor | None = None
    if msa_drop_mask is not None:
        drop_evo = msa_drop_mask.to(device=device, dtype=torch.bool)
    if evo_ctx_drop_mask is not None:
        ed = evo_ctx_drop_mask.to(device=device, dtype=torch.bool)
        drop_evo = ed if drop_evo is None else (drop_evo | ed)

    if drop_evo is not None:
        keep_e = (~drop_evo)[:, None, None, None]
        log_p4_feat = torch.where(keep_e, log_p4_feat, torch.full_like(log_p4_feat, -math.log(4.0) / 10.0))
        p4_fels = torch.where(keep_e, p4_fels, torch.full_like(p4_fels, 0.25))
        z_fels = torch.where(keep_e, z_fels, torch.zeros_like(z_fels))
        logL_rel = torch.where(keep_e.unsqueeze(-1), logL_rel, torch.zeros_like(logL_rel))
        m_obs = m_obs * keep_e.to(torch.float32)

    # Local ungapped target consistency (self_agree + hollow ±10 bp flank_agree)
    if not target_gap_free and (perm_bt is None or ug_valid_bt is None):
        valid_btl = (target_ids.permute(0, 2, 1).reshape(bt, l) != GAP)
        perm_bt, ug_valid_bt = compute_ungapped_perm(valid_btl)
    t_unmasked = (((target_ids >= 1) & (target_ids <= 4)) & (~target_mask_pos.bool())).to(torch.float32)
    t_oh = F.one_hot(target_ids.clamp(0, 5), num_classes=6)[..., 1:5].to(torch.float32) * t_unmasked.unsqueeze(-1)
    self_agree = (p4_fels * t_oh).sum(dim=-1, keepdim=True) * m_obs
    sa_valid = (t_unmasked * m_obs.squeeze(-1)).permute(0, 2, 1).reshape(bt, l, 1)
    sa_val = (self_agree.squeeze(-1).permute(0, 2, 1).reshape(bt, l, 1)) * sa_valid
    fa_sum = hollow_ungapped_flank_sum(sa_val, perm_bt, ug_valid_bt, flank_radius=flank_radius)
    fa_cnt = hollow_ungapped_flank_sum(sa_valid, perm_bt, ug_valid_bt, flank_radius=flank_radius)
    flank_agree = (fa_sum / fa_cnt.clamp(min=1.0)).view(b, t, l, 1).permute(0, 2, 1, 3)

    if rich_evo_ctx:
        if c_base_prob is None or c_has_obs is None:
            assert source_ids is not None
            c_base_prob, c_has_obs = compute_clade_base_summary(
                source_ids, clade_onehot, is_identity_clade=is_identity_clade,
            )
        if c_base_prob.shape[0] == 1 and b > 1:
            c_base_prob = c_base_prob.expand(b, -1, -1, -1)
            c_has_obs = c_has_obs.expand(b, -1, -1)
        c = clade_onehot.shape[1]
        clade_present_s = (c_has_obs.sum(dim=1) > 0.5)
        own_c = F.one_hot(clade_id[target_species], num_classes=c).bool()
        allow_f = ((~own_c) & clade_present_s[:, None, :]).to(torch.float32)
        allow_bct = allow_f.transpose(1, 2)

        len_max = len_t.amax(dim=1, keepdim=True).clamp(min=1e-4)
        tree_cov = (len_t / len_max).clamp(0.0, 1.0).unsqueeze(-1) * m_obs
        c_obs_col = torch.matmul(c_has_obs, allow_bct)
        c_avail_win = allow_f.sum(dim=-1)[:, None, :].clamp(min=1.0)
        rel_cov = (c_obs_col / c_avail_win).clamp(0.0, 1.0).unsqueeze(-1)

        d_norm = (clade_dist[target_species].float() / float(dist_scale)).clamp(min=0.0)
        d_allow = d_norm * allow_f
        max_d_obs = (c_has_obs[:, :, None, :] * d_allow[:, None, :, :]).amax(dim=-1, keepdim=True)
        log_max_d_obs = torch.log1p(max_d_obs)

        w_deep_gate = torch.sigmoid((d_norm - 0.70) / 0.15)
        w_deep = (allow_f * w_deep_gate).transpose(1, 2)
        w_shal = (allow_f * (1.0 - w_deep_gate)).transpose(1, 2)
        c_shal = torch.matmul(c_has_obs, w_shal).unsqueeze(-1)
        c_deep = torch.matmul(c_has_obs, w_deep).unsqueeze(-1)
        prior_c = 0.10
        p4_shal = (torch.matmul(c_base_prob, w_shal[:, None, :, :]).permute(0, 1, 3, 2) + prior_c) / (c_shal + 4.0 * prior_c)
        p4_deep = (torch.matmul(c_base_prob, w_deep[:, None, :, :]).permute(0, 1, 3, 2) + prior_c) / (c_deep + 4.0 * prior_c)
        ent_shal = -(p4_shal * p4_shal.clamp(min=1e-9).log()).sum(dim=-1, keepdim=True) / math.log(4.0)
        ent_deep = -(p4_deep * p4_deep.clamp(min=1e-9).log()).sum(dim=-1, keepdim=True) / math.log(4.0)
        has_shal = c_shal > 0.25
        has_deep = c_deep > 0.25
        ent_shal = torch.where(has_shal, ent_shal, torch.ones_like(ent_shal))
        ent_deep = torch.where(has_deep, ent_deep, torch.ones_like(ent_deep))
        agree_sd = torch.where(has_shal & has_deep, (p4_shal * p4_deep).sum(dim=-1, keepdim=True), torch.full_like(ent_shal, 0.25))
        log_cov_deep = torch.log1p(c_deep)
        extra7 = torch.cat([tree_cov, rel_cov, log_max_d_obs, ent_shal, ent_deep, agree_sd, log_cov_deep], dim=-1)
        if drop_evo is not None:
            keep_e = (~drop_evo)[:, None, None, None]
            neut7 = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.25, 0.0], dtype=extra7.dtype, device=device).view(1, 1, 1, 7)
            extra7 = torch.where(keep_e, extra7, neut7.expand_as(extra7))
        phylo_base_ctx = torch.cat([log_p4_feat, self_agree, flank_agree, extra7], dim=-1).permute(0, 2, 1, 3).contiguous()
    else:
        phylo_base_ctx = torch.cat([log_p4_feat, self_agree, flank_agree], dim=-1).permute(0, 2, 1, 3).contiguous()
    return rate_ctx_9, phylo_base_ctx, z_fels, logL_rel, m_obs, fels_lrt


def _bound_v9_depth(
    rate_ctx_9: torch.Tensor,
    phylo_base_ctx: torch.Tensor | None,
    *,
    rich_evo_ctx: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Smoothly saturate unbounded tree-depth scalars so deep-tree zero-shot inference
    (e.g. Amniota50 L_tree~7 -> multiz100way L_tree~22) never triggers OOD beta suppression."""
    rc = rate_ctx_9.clone()
    rc[..., -1] = torch.tanh(rc[..., -1] / 2.5)
    if phylo_base_ctx is None or not rich_evo_ctx:
        return rc, phylo_base_ctx
    pc = phylo_base_ctx.clone()
    # Channel 8 = log_max_d_obs, Channel 12 = log_cov_deep (all other 11 channels are bounded in [-1.5, 1])
    pc[..., 8] = torch.tanh(pc[..., 8] / 1.2)
    pc[..., 12] = torch.tanh(pc[..., 12] / 2.5)
    return rc, pc


class Stage1SeqBlock(nn.Module):
    """Pure horizontal cis-DNA syntax block (Stage 1 of PhyloAxial v9, ZERO CladeCrossAttention)."""

    def __init__(
        self,
        dim: int,
        heads: int,
        ffn: int,
        *,
        layer_idx: int = 0,
        multiscale_rope: bool = True,
        row_gate: bool = True,
        value_residual: bool = True,
    ) -> None:
        super().__init__()
        self.row_norm = nn.LayerNorm(dim)
        self.row_attn = TargetRowAttention(
            dim, heads, layer_idx=layer_idx, multiscale_rope=multiscale_rope,
            row_gate=row_gate, value_residual=value_residual,
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, ffn)

    def forward(
        self,
        x_btld: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        row_key_mask: torch.Tensor | None,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, l, d = x_btld.shape
        row_delta, v0_next = self.row_attn(
            self.row_norm(x_btld).reshape(b * t, l, d),
            cos=cos, sin=sin, key_mask=row_key_mask, v0=v0,
        )
        x_btld = x_btld + row_delta.view(b, t, l, d)
        x_btld = x_btld + self.ffn(self.ffn_norm(x_btld))
        return x_btld, v0_next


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
        fire_mode: str = "log",
        use_gap_bias: bool = False,
    ) -> None:
        super().__init__()
        self.head_dim = dim // int(heads)
        self.cross_heads = int(cross_heads) if cross_heads is not None else max(1, int(heads) // 2)
        self.inner_dim = self.cross_heads * self.head_dim
        self.diff_cross = bool(diff_cross)
        self.q_heads = (2 * self.cross_heads) if self.diff_cross else self.cross_heads
        self.q_dim = self.q_heads * self.head_dim
        self.scale = self.head_dim ** -0.5
        self.use_gap_bias = bool(use_gap_bias)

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
        self.fire_bias = ContinuousFIREBias(
            in_extra=extra_pair_dim, heads=self.q_heads, hidden=48, fire_mode=fire_mode,
        )
        self.flank_bias_w = nn.Parameter(torch.zeros(2, self.q_heads))
        if self.use_gap_bias:
            self.gap_bias_w = nn.Parameter(torch.zeros(self.q_heads))
        else:
            self.gap_bias_w = None
        self.out = nn.Linear(self.inner_dim, dim)

    def forward(
        self,
        x_btld: torch.Tensor,            # (B, T, L, D)
        k_blhcd: torch.Tensor,           # (B_or_1, L, h, C, dh) pre-projected & normalized
        v_blhcd: torch.Tensor,           # (B_or_1, L, h, C, dh)
        tc_dist: torch.Tensor,           # (B, T, C)
        tc_local: torch.Tensor,          # (B, T, C, extra_pair_dim)
        tc_flank: torch.Tensor,          # (B, L, T, C, 2) (pre-cast to compute_dtype)
        cross_mask_bias: torch.Tensor,   # (B, 1_or_L, 1, T, C) additive (0 or -inf)
        has_any_key: torch.Tensor,       # (B, 1_or_L, T, 1) compute_dtype (0 when all clades blocked)
        dist_scale: float = DEFAULT_DIST_SCALE,
        *,
        precomp_d: torch.Tensor | None = None,
        precomp_log3: torch.Tensor | None = None,
        clade_is_gap: torch.Tensor | None = None,  # optional (B_or_1, L, C) float
    ) -> torch.Tensor:
        b, t, l, _ = x_btld.shape
        c = k_blhcd.shape[3]
        h = self.cross_heads
        dh = self.head_dim
        shared_kv = (k_blhcd.shape[0] == 1 and b > 1)

        if self.diff_cross:
            q_raw, lam_raw, gate_raw = self.qlg_proj(x_btld).split([self.q_dim, h, self.inner_dim], dim=-1)
            q_normed = self.q_norm(q_raw.view(b, t, l, h, 2, dh))  # (B, T, L, h, 2, dh)
            bias = self.fire_bias(
                tc_dist, extra=tc_local, dist_scale=dist_scale,
                precomp_d=precomp_d, precomp_log3=precomp_log3,
            ).view(b, t, c, h, 2).permute(0, 3, 4, 1, 2)[:, None]
            flank_b = torch.matmul(
                tc_flank.to(q_normed.dtype) if tc_flank.dtype != q_normed.dtype else tc_flank,
                self.flank_bias_w.to(q_normed.dtype),
            ).view(b, l, t, c, h, 2).permute(0, 1, 4, 5, 2, 3)
            if shared_kv:
                # Shared-KV Tensor-Core GEMM: pack B into query axis so K/V are read ONCE from HBM!
                q_pack = q_normed.permute(2, 3, 0, 4, 1, 5).reshape(1, l, h, b * 2 * t, dh)
                scores = (torch.matmul(q_pack, k_blhcd.transpose(-1, -2)) * self.scale).view(l, h, b, 2, t, c).permute(2, 0, 1, 3, 4, 5)
                scores = scores + bias.to(scores.dtype) + flank_b.to(scores.dtype) + cross_mask_bias.to(scores.dtype).unsqueeze(3)
                if self.gap_bias_w is not None and clade_is_gap is not None:
                    gb = clade_is_gap.to(scores.dtype)[:, :, None, None, None, :] * self.gap_bias_w.to(scores.dtype).view(1, 1, h, 2, 1, 1)
                    scores = scores + gb
                attn = torch.softmax(scores.float(), dim=-1).to(v_blhcd.dtype)
                attn_pack = attn.permute(1, 2, 0, 3, 4, 5).reshape(1, l, h, b * 2 * t, c)
                out_pair = torch.matmul(attn_pack, v_blhcd).view(l, h, b, 2, t, dh).permute(2, 0, 1, 3, 4, 5)
            else:
                q = q_normed.permute(0, 2, 3, 4, 1, 5).reshape(b, l, h, 2 * t, dh)
                scores = (torch.matmul(q, k_blhcd.transpose(-1, -2)) * self.scale).view(b, l, h, 2, t, c)
                scores = scores + bias.to(scores.dtype) + flank_b.to(scores.dtype) + cross_mask_bias.to(scores.dtype).unsqueeze(3)
                if self.gap_bias_w is not None and clade_is_gap is not None:
                    gb = clade_is_gap.to(scores.dtype)[:, :, None, None, None, :] * self.gap_bias_w.to(scores.dtype).view(1, 1, h, 2, 1, 1)
                    scores = scores + gb
                scores = scores.reshape(b, l, h, 2 * t, c)
                attn = torch.softmax(scores.float(), dim=-1).to(v_blhcd.dtype)
                out_pair = torch.matmul(attn, v_blhcd).view(b, l, h, 2, t, dh)
            lam = torch.sigmoid(lam_raw).permute(0, 2, 3, 1).unsqueeze(-1).to(out_pair.dtype)  # (B, L, h, T, 1)
            out = out_pair[:, :, :, 0] - lam * out_pair[:, :, :, 1]  # (B, L, h, T, dh)
        else:
            q_raw, gate_raw = self.qlg_proj(x_btld).split([self.q_dim, self.inner_dim], dim=-1)
            q_normed = self.q_norm(q_raw.view(b, t, l, h, dh))
            bias = self.fire_bias(
                tc_dist, extra=tc_local, dist_scale=dist_scale,
                precomp_d=precomp_d, precomp_log3=precomp_log3,
            ).permute(0, 3, 1, 2)[:, None]
            flank_b = torch.matmul(
                tc_flank.to(q_normed.dtype) if tc_flank.dtype != q_normed.dtype else tc_flank,
                self.flank_bias_w.to(q_normed.dtype),
            ).permute(0, 1, 4, 2, 3)
            if shared_kv:
                q_pack = q_normed.permute(2, 3, 0, 1, 4).reshape(1, l, h, b * t, dh)
                scores = (torch.matmul(q_pack, k_blhcd.transpose(-1, -2)) * self.scale).view(l, h, b, t, c).permute(2, 0, 1, 3, 4)
                scores = scores + bias.to(scores.dtype) + flank_b.to(scores.dtype) + cross_mask_bias.to(scores.dtype)
                if self.gap_bias_w is not None and clade_is_gap is not None:
                    gb = clade_is_gap.to(scores.dtype)[:, :, None, None, :] * self.gap_bias_w.to(scores.dtype).view(1, 1, h, 1, 1)
                    scores = scores + gb
                attn = torch.softmax(scores.float(), dim=-1).to(v_blhcd.dtype)
                attn_pack = attn.permute(1, 2, 0, 3, 4).reshape(1, l, h, b * t, c)
                out = torch.matmul(attn_pack, v_blhcd).view(l, h, b, t, dh).permute(2, 0, 1, 3, 4)
            else:
                q = q_normed.permute(0, 2, 3, 1, 4)
                scores = torch.matmul(q, k_blhcd.transpose(-1, -2)) * self.scale
                scores = scores + bias.to(scores.dtype) + flank_b.to(scores.dtype) + cross_mask_bias.to(scores.dtype)
                if self.gap_bias_w is not None and clade_is_gap is not None:
                    gb = clade_is_gap.to(scores.dtype)[:, :, None, None, :] * self.gap_bias_w.to(scores.dtype).view(1, 1, h, 1, 1)
                    scores = scores + gb
                attn = torch.softmax(scores.float(), dim=-1).to(v_blhcd.dtype)
                out = torch.matmul(attn, v_blhcd)

        out = out.permute(0, 3, 1, 2, 4).reshape(b, t, l, self.inner_dim)
        out = out * torch.sigmoid(gate_raw)
        # Apply has_any_key *after* self.out so N=1 / msa_drop produces exact 0.0 cross-clade residual (no out.bias leak)
        return self.out(out) * has_any_key.permute(0, 2, 1, 3).to(out.dtype)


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
        extra_pair_dim: int = 2,
        multiscale_rope: bool = True,
        row_gate: bool = True,
        value_residual: bool = True,
        diff_cross: bool = True,
        fire_mode: str = "log",
        use_gap_bias: bool = False,
    ) -> None:
        super().__init__()
        self.row_norm = nn.LayerNorm(dim)
        self.row_attn = TargetRowAttention(
            dim, heads, layer_idx=layer_idx, multiscale_rope=multiscale_rope,
            row_gate=row_gate, value_residual=value_residual,
        )
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attn = CladeCrossAttention(
            dim, heads, d_src=d_src, cross_heads=cross_heads, extra_pair_dim=extra_pair_dim,
            diff_cross=diff_cross, fire_mode=fire_mode, use_gap_bias=use_gap_bias,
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
        row_key_mask: torch.Tensor | None,
        cross_mask_bias: torch.Tensor,
        has_any_key: torch.Tensor,
        v0: torch.Tensor | None = None,
        dist_scale: float = DEFAULT_DIST_SCALE,
        precomp_d: torch.Tensor | None = None,
        precomp_log3: torch.Tensor | None = None,
        clade_is_gap: torch.Tensor | None = None,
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
            precomp_d=precomp_d,
            precomp_log3=precomp_log3,
            clade_is_gap=clade_is_gap,
        )
        x_btld = x_btld + self.ffn(self.ffn_norm(x_btld))
        return x_btld, v0_next


class CladeAxialMSA(nn.Module):
    """Species-Agnostic PhyloAxial MSA Transformer (~34.2M–35.2M params).

    Supports both legacy ``v7`` (``seq_layers=0``) and unified staged ``v9``
    (``seq_layers=3, layers=6, phylobayes=True, rich_evo_ctx=True``):
      1) Stage 1 (``seq_layers=3``, Layers 0..2): Pure cis-DNA syntax trunk seeing ONLY
         target DNA, species stats, and base-agnostic ``rate_ctx_9`` (0 outgroup A/C/G/T),
         with de-neutralized Layer-3 readout ``head_seq`` (callable alone via ``syntax_only=True``);
      2) Full-rank ``O(C)`` Outgroup Clade Encoder (``d_src=256, src_conv_blocks=2, clade_row_layers=3``);
      3) Stage 2 (``layers=6``, Layers 3..8): Full early-fusion ``CladeAxialBlock`` trunk with
         ``phylo_base_ctx_13``, per-clade quality & gap-bias ``CladeCrossAttention``, fresh
         ``v0`` reset, and full-strength ``PhyloBayes`` contextual rate prior ``pi_k(h)``;
      4) Built-in hollow 7-mer ``NeutralLocalHead`` for single-pass reference-free cLLR.
    Also exposes ``encode_source_context()`` + ``forward_with_source_cache()`` for 3-15x faster
    ``L x L`` Jacobian / nucleotide-dependency maps and dense window VEP.
    """

    def __init__(
        self,
        dim: int = 512,
        heads: int = 8,
        layers: int = 8,
        ffn: int = 1408,
        cross_heads: int | None = None,
        d_src: int = 192,
        src_conv_blocks: int = 1,
        tgt_conv_blocks: int = 1,
        clade_row_layers: int = 2,
        pool_heads: int = 4,
        stats_dim: int = 0,
        stats_dropout: float = 0.0,
        multiscale_rope: bool = True,
        own_clade_mask_mode: str = "all_pos",
        clade_evo_ctx: bool = True,
        evo_ctx_version: int = 3,
        fels_n_rates: int = len(DEFAULT_FELS_RATES),
        fels_logit_residual: bool = False,
        col_prior: float = 0.10,
        fire_mode: str = "log",
        use_target_gap_proj: bool = False,
        neutral_head: bool = True,
        neutral_window_comp: bool = True,
        row_gate: bool = True,
        value_residual: bool = True,
        diff_cross: bool = True,
        seq_layers: int = 0,
        phylobayes: bool = False,
        rich_evo_ctx: bool = False,
        bounded_depth_ctx: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.cross_heads = int(cross_heads) if cross_heads is not None else max(1, int(heads) // 2)
        self.layers = int(layers)
        self.seq_layers = int(seq_layers)
        self.ffn = int(ffn)
        self.d_src = int(d_src)
        self.src_conv_blocks = int(src_conv_blocks)
        self.tgt_conv_blocks = int(tgt_conv_blocks)
        self.clade_row_layers = int(clade_row_layers)
        self.pool_heads = int(pool_heads)
        self.stats_dim = int(stats_dim)
        self.stats_dropout = float(stats_dropout)
        self.multiscale_rope = bool(multiscale_rope)
        assert own_clade_mask_mode in ("masked_pos", "all_pos", "hybrid")
        self.own_clade_mask_mode = own_clade_mask_mode
        self.use_clade_evo_ctx = bool(clade_evo_ctx)
        self.evo_ctx_version = int(evo_ctx_version)
        self.fels_n_rates = int(fels_n_rates)
        self.fels_logit_residual = bool(fels_logit_residual)
        self.phylobayes = bool(phylobayes)
        self.rich_evo_ctx = bool(rich_evo_ctx)
        self.bounded_depth_ctx = bool(bounded_depth_ctx)
        self.col_prior = float(col_prior)
        self.fire_mode = str(fire_mode)
        self.use_target_gap_proj = bool(use_target_gap_proj)
        self.use_neutral_head = bool(neutral_head)
        self.neutral_window_comp = bool(neutral_window_comp)
        self.row_gate = bool(row_gate)
        self.value_residual = bool(value_residual)
        self.diff_cross = bool(diff_cross)

        if self.seq_layers > 0 and not (self.use_clade_evo_ctx and self.evo_ctx_version >= 3):
            raise ValueError("seq_layers > 0 (PhyloAxial v9 staged mode) requires clade_evo_ctx=True and evo_ctx_version>=3")
        if self.phylobayes and not (self.fels_logit_residual and self.use_clade_evo_ctx and self.evo_ctx_version >= 3):
            raise ValueError("phylobayes=True requires fels_logit_residual=True, clade_evo_ctx=True, and evo_ctx_version>=3")

        self.target_embed = nn.Embedding(VOCAB, dim)
        self.target_local_convs = nn.ModuleList(
            [
                DepthwiseGatedConvBlock(dim, kernel_size=7, dilation=d, zero_init_out=True)
                for d in [1, 2, 4][: max(0, self.tgt_conv_blocks)]
            ]
        )
        if self.use_target_gap_proj:
            self.target_gap_proj = nn.Linear(2, dim)
            nn.init.normal_(self.target_gap_proj.weight, std=1e-3)
            nn.init.zeros_(self.target_gap_proj.bias)
        else:
            self.target_gap_proj = None

        if self.seq_layers > 0:
            # Staged PhyloAxial v9: Stage 1 sees ONLY base-agnostic rate_ctx_9;
            # Stage 2 receives outgroup base features phylo_base_ctx (13 or 6 dims).
            self.evo_ctx_proj = None
            self.rate_ctx_proj = nn.Sequential(
                nn.Linear(self.fels_n_rates + 1, 64),
                nn.SiLU(),
                nn.Linear(64, dim),
            )
            nn.init.normal_(self.rate_ctx_proj[-1].weight, std=1e-3)
            nn.init.zeros_(self.rate_ctx_proj[-1].bias)

            phylo_ctx_dim = 13 if self.rich_evo_ctx else 6
            self.phylo_ctx_proj = nn.Sequential(
                nn.Linear(phylo_ctx_dim, 128),
                nn.SiLU(),
                nn.Linear(128, dim),
            )
            nn.init.normal_(self.phylo_ctx_proj[-1].weight, std=1e-3)
            nn.init.zeros_(self.phylo_ctx_proj[-1].bias)

            self.seq_blocks = nn.ModuleList(
                [
                    Stage1SeqBlock(
                        dim, heads, ffn,
                        layer_idx=idx,
                        multiscale_rope=multiscale_rope,
                        row_gate=self.row_gate,
                        value_residual=self.value_residual,
                    )
                    for idx in range(self.seq_layers)
                ]
            )
            self.seq_norm = nn.LayerNorm(dim)
            self.head_seq = nn.Linear(dim, VOCAB)
        else:
            self.rate_ctx_proj = None
            self.phylo_ctx_proj = None
            self.seq_blocks = nn.ModuleList()
            self.seq_norm = None
            self.head_seq = None
            if self.use_clade_evo_ctx:
                if self.evo_ctx_version <= 1:
                    self.evo_ctx_proj = nn.Linear(9, dim)
                    nn.init.normal_(self.evo_ctx_proj.weight, std=1e-3)
                    nn.init.zeros_(self.evo_ctx_proj.bias)
                else:
                    if self.evo_ctx_version >= 3:
                        evo_in = (self.fels_n_rates + 14) if self.rich_evo_ctx else (self.fels_n_rates + 7)
                    else:
                        evo_in = 17
                    self.evo_ctx_proj = nn.Sequential(
                        nn.Linear(evo_in, 128 if self.rich_evo_ctx else 64),
                        nn.SiLU(),
                        nn.Linear(128 if self.rich_evo_ctx else 64, dim),
                    )
                    nn.init.normal_(self.evo_ctx_proj[-1].weight, std=1e-3)
                    nn.init.zeros_(self.evo_ctx_proj[-1].bias)
            else:
                self.evo_ctx_proj = None

        if self.stats_dim > 0:
            self.stats_proj = nn.Linear(self.stats_dim, dim)
            nn.init.normal_(self.stats_proj.weight, std=1e-3)
            nn.init.zeros_(self.stats_proj.bias)
        else:
            self.stats_proj = None

        if self.use_neutral_head:
            self.neutral_head = NeutralLocalHead(
                stats_dim=self.stats_dim,
                emb_dim=24,
                hidden=256,
                stats_dropout=min(0.10, self.stats_dropout),
                use_window_comp=self.neutral_window_comp,
            )
        else:
            self.neutral_head = None

        self.source_encoder = SourceLocalEncoder(d_src=self.d_src, n_blocks=self.src_conv_blocks)
        self.clade_pool = VectorizedCladePool(d_src=self.d_src, pool_heads=self.pool_heads, fire_mode=self.fire_mode)
        self.clade_row_blocks = nn.ModuleList(
            [CladeRowBlock(self.d_src, multiscale_rope=multiscale_rope) for _ in range(max(0, self.clade_row_layers))]
        )
        n_kv_banks = 2 if layers >= 2 else 1
        self.clade_kv_banks = nn.ModuleList(
            [CladeKVBank(self.d_src, self.cross_heads, dim // heads) for _ in range(n_kv_banks)]
        )

        extra_pair_dim = 4 if self.rich_evo_ctx else 2
        self.blocks = nn.ModuleList(
            [
                CladeAxialBlock(
                    dim, heads, ffn, d_src=self.d_src,
                    layer_idx=idx,
                    cross_heads=self.cross_heads,
                    extra_pair_dim=extra_pair_dim,
                    multiscale_rope=multiscale_rope,
                    row_gate=self.row_gate,
                    value_residual=self.value_residual,
                    diff_cross=self.diff_cross,
                    fire_mode=self.fire_mode,
                    use_gap_bias=self.rich_evo_ctx,
                )
                for idx in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, VOCAB)
        if self.fels_logit_residual:
            if not (self.use_clade_evo_ctx and self.evo_ctx_version >= 3):
                raise ValueError("fels_logit_residual=True requires clade_evo_ctx=True and evo_ctx_version=3")
            # Context-adaptive Felsenstein residual gate beta(h_norm) = softplus(w^T h_norm + b)
            # Initialized at b=-0.2 -> softplus(-0.2) ~= 0.60, 0 extra risk of saturating early training.
            self.fels_beta_proj = nn.Linear(dim, 1)
            nn.init.zeros_(self.fels_beta_proj.weight)
            nn.init.constant_(self.fels_beta_proj.bias, -0.2)
            if self.phylobayes:
                # Zero-init contextual rate prior pi_k(h_norm): exact uniform Felsenstein at step 0
                self.rate_prior_proj = nn.Linear(dim, self.fels_n_rates)
                nn.init.zeros_(self.rate_prior_proj.weight)
                nn.init.zeros_(self.rate_prior_proj.bias)
            else:
                self.rate_prior_proj = None
        else:
            self.fels_beta_proj = None
            self.rate_prior_proj = None

    def _encode_clades_and_kv(
        self,
        source_ids: torch.Tensor,
        clade_id: torch.Tensor,
        clade_onehot: torch.Tensor,
        in_clade_dist: torch.Tensor,
        in_clade_min_dist: torch.Tensor | None,
        dist_scale: float,
        *,
        is_identity_clade: bool = False,
        return_has_base: bool = False,
    ) -> tuple:
        """Run ``SourceLocalEncoder -> VectorizedCladePool -> CladeRowBlocks -> CladeKVBanks``."""
        src_h = self.source_encoder(source_ids)  # (B, L, N, d_src)
        src_clade, clade_present, clade_has_base = self.clade_pool(
            src_h, source_ids, clade_id, clade_onehot, in_clade_dist,
            in_clade_min_dist=in_clade_min_dist, dist_scale=dist_scale,
            is_identity_clade=is_identity_clade,
        )  # (B, L, C, d_src), (B, C) bool, (B, L, C) bool

        if len(self.clade_row_blocks) > 0:
            b, l, c, d_s = src_clade.shape
            valid_c = clade_has_base.permute(0, 2, 1).contiguous().reshape(b * c, l)  # (B*C, L)
            pos_c = torch.cumsum(valid_c.long(), dim=1)
            cos_c, sin_c = self.clade_row_blocks[0].rope.precompute(pos_c)
            key_mask_c = build_row_key_mask(valid_c, legacy_eye_mask=False)
            c_dtype = (
                torch.get_autocast_dtype("cuda")
                if (src_clade.is_cuda and torch.is_autocast_enabled())
                else src_clade.dtype
            )
            cos_c = cos_c.to(c_dtype)
            sin_c = sin_c.to(c_dtype)
            xc = src_clade.permute(0, 2, 1, 3).contiguous().reshape(b * c, l, d_s)
            for cblk in self.clade_row_blocks:
                xc = cblk(xc, cos_c, sin_c, key_mask_c)
            src_clade = xc.view(b, c, l, d_s).permute(0, 2, 1, 3).contiguous()

        kv_stages = [bank(src_clade) for bank in self.clade_kv_banks]
        if return_has_base:
            return kv_stages, clade_present, clade_has_base
        return kv_stages, clade_present

    @torch.no_grad()
    def encode_source_context(
        self,
        source_ids: torch.Tensor,          # (B_src, L, N) — e.g. B_src=1 per genomic window
        clade_id: torch.Tensor,            # (N,)
        clade_onehot: torch.Tensor,        # (N, C)
        in_clade_dist: torch.Tensor,       # (N,)
        clade_dist: torch.Tensor,          # (N, C)
        *,
        in_clade_min_dist: torch.Tensor | None = None,
        phylo_pack: dict[str, object] | None = None,
        query_species: int | None = None,  # if set, pre-gathers exact single-query Felsenstein!
        dist_scale: float = DEFAULT_DIST_SCALE,
        is_identity_clade: bool = False,
    ) -> dict[str, object]:
        """Precompute static source clade KVs, base summary, and Felsenstein tree messages ONCE.

        Reuse the returned cache across all ``3 * L = 384`` single-base target perturbations
        in an ``L x L`` Jacobian / nucleotide-dependency map or dense window VEP scan for
        a ``4-10x`` speedup (exact bit-equivalent to calling full ``forward`` repeatedly).
        """
        kv_stages, clade_present, clade_has_base = self._encode_clades_and_kv(
            source_ids, clade_id, clade_onehot, in_clade_dist, in_clade_min_dist, dist_scale,
            is_identity_clade=is_identity_clade, return_has_base=True,
        )
        c_base_prob, c_has_obs = compute_clade_base_summary(
            source_ids, clade_onehot, is_identity_clade=is_identity_clade,
        )
        cached_fels = None
        if self.use_clade_evo_ctx and self.evo_ctx_version >= 3:
            if phylo_pack is None:
                raise ValueError("evo_ctx_version=3 requires phylo_pack in encode_source_context")
            if query_species is not None:
                q_cid = clade_id[int(query_species)]
                mask_sp = (clade_id == q_cid)
                cached_fels = felsenstein_single_leaf(
                    source_ids, phylo_pack, int(query_species), mask_species=mask_sp,
                )
            else:
                down_logL, down_len, down_obs = felsenstein_inside_outside(source_ids, phylo_pack)
                cached_fels = ("full", down_logL, down_len, down_obs)
        return {
            "kv_stages": kv_stages,
            "clade_present": clade_present,
            "clade_has_base": clade_has_base,
            "c_base_prob": c_base_prob,
            "c_has_obs": c_has_obs,
            "cached_fels": cached_fels,
            "clade_id": clade_id,
            "clade_onehot": clade_onehot,
            "clade_dist": clade_dist,
            "phylo_pack": phylo_pack,
            "dist_scale": dist_scale,
            "query_species": query_species,
            "is_identity_clade": is_identity_clade,
            "source_ids": source_ids if (self.use_clade_evo_ctx and self.evo_ctx_version < 3) else None,
        }

    def forward_hidden(
        self,
        target_ids: torch.Tensor,          # (B, L, T)
        source_ids: torch.Tensor | None,   # (B, L, N) (may be None when source_cache is provided)
        target_species: torch.Tensor,      # (B, T) long species indices in [0, N-1]
        clade_id: torch.Tensor,            # (N,) long in [0, C-1]
        clade_onehot: torch.Tensor,        # (N, C) float32
        in_clade_dist: torch.Tensor,       # (N,) float32
        clade_dist: torch.Tensor,          # (N, C) float32
        *,
        in_clade_min_dist: torch.Tensor | None = None,  # (N,) float32
        phylo_pack: dict[str, object] | None = None,    # packed PhyloTree for evo_ctx_version=3
        target_mask_pos: torch.Tensor | None = None,    # (B, L, T) bool
        target_stats: torch.Tensor | None = None,       # (B, T, stats_dim) float32
        msa_drop_mask: torch.Tensor | None = None,      # (B,) bool: True => pure N=1 single-sequence mode
        evo_ctx_drop_mask: torch.Tensor | None = None,  # (B,) bool: True => drop evo_ctx to uniform prior
        dist_scale: float = DEFAULT_DIST_SCALE,
        source_cache: dict[str, object] | None = None,  # optional cache from encode_source_context()
        precomputed_fels: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        is_identity_clade: bool = False,
        target_gap_free: bool = False,
        return_fels_res: bool = False,
        syntax_only: bool = False,
    ) -> torch.Tensor | tuple:
        """Return target hidden states ``(B, L, T, D)`` (or tuple with Stage-1 / Felsenstein tensors)."""
        b, l, t = target_ids.shape
        bt = b * t
        c = clade_onehot.shape[1]
        device = target_ids.device
        use_v9_path = bool(self.seq_layers > 0 or self.phylobayes or self.rich_evo_ctx)
        if syntax_only and self.seq_layers <= 0:
            raise ValueError("syntax_only=True requires a staged PhyloAxial v9 model with seq_layers > 0")

        # 1. Target embeddings + ungapped local motif/codon conv + ungapped Multi-Scale RoPE
        rope_mod = self.seq_blocks[0].row_attn.rope if self.seq_layers > 0 else self.blocks[0].row_attn.rope
        tok_btl = target_ids.permute(0, 2, 1).contiguous()  # (B, T, L)
        if target_gap_free:
            # Gap-free fast path (e.g. multiz100way human VEP & Jacobian):
            # skip argsort/gather/scatter AND unlock hardware FlashAttention-2 (row_key_mask=None)!
            perm_bt, ug_valid_bt = None, None
            pos_t = torch.arange(1, l + 1, device=device, dtype=torch.long).unsqueeze(0).expand(bt, l)
            cos, sin = rope_mod.precompute(pos_t)
            row_key_mask = None
            x = self.target_embed(tok_btl)  # (B, T, L, D)
            if len(self.target_local_convs) > 0:
                x_flat = x.reshape(bt, l, self.dim)
                for blk in self.target_local_convs:
                    x_flat = blk(x_flat, valid_mask=None)
                x = x_flat.view(b, t, l, self.dim)
        else:
            flat_t = tok_btl.reshape(bt, l)
            valid_t = flat_t != GAP
            perm_bt, ug_valid_bt = compute_ungapped_perm(valid_t)
            pos_t = torch.cumsum(valid_t.long(), dim=1)  # fixed monotonic gap pos (v3+ winner)
            cos, sin = rope_mod.precompute(pos_t)
            row_key_mask = build_row_key_mask(valid_t, legacy_eye_mask=False)
            x = self.target_embed(tok_btl)  # (B, T, L, D)
            if len(self.target_local_convs) > 0:
                x = apply_ungapped_conv_blocks(
                    x.reshape(bt, l, self.dim), valid_t, self.target_local_convs,
                    perm=perm_bt, ug_valid=ug_valid_bt,
                ).view(b, t, l, self.dim)
        if self.target_gap_proj is not None:
            is_gap = (tok_btl == GAP).to(torch.float32)
            gap_edge = torch.stack(
                [F.pad(is_gap[:, :, :-1], (1, 0), value=0.0), F.pad(is_gap[:, :, 1:], (0, 1), value=0.0)],
                dim=-1,
            )
            x = x + self.target_gap_proj(gap_edge.to(x.dtype))
        if self.stats_proj is not None and target_stats is not None:
            st = target_stats.to(device=device, dtype=x.dtype)
            if self.training and self.stats_dropout > 0.0:
                keep = (torch.rand((b, t, 1), device=device) >= self.stats_dropout).to(st.dtype)
                st = st * keep
            x = x + self.stats_proj(st).unsqueeze(2)

        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x.is_cuda and torch.is_autocast_enabled())
            else x.dtype
        )
        cos = cos.to(compute_dtype)
        sin = sin.to(compute_dtype)

        # Unpack cached Felsenstein / base summary if source_cache is provided
        c_base_prob = None
        c_has_obs = None
        cached_fels = precomputed_fels
        if source_cache is not None:
            c_base_prob = source_cache["c_base_prob"]  # type: ignore[assignment]
            c_has_obs = source_cache["c_has_obs"]  # type: ignore[assignment]
            cf_raw = source_cache["cached_fels"]
            if cf_raw is not None and cached_fels is None:
                if isinstance(cf_raw, tuple) and len(cf_raw) == 4 and cf_raw[0] == "full":
                    _, d_ll, d_len, d_obs = cf_raw
                    if d_ll.shape[0] == 1 and b > 1:
                        d_ll = d_ll.expand(b, -1, -1, -1, -1)
                        d_len = d_len.expand(b, -1, -1)
                        d_obs = d_obs.expand(b, -1, -1)
                    cached_fels = gather_target_felsenstein(d_ll, d_len, d_obs, target_species, phylo_pack)
                else:
                    cached_fels = cf_raw  # type: ignore[assignment]

        m_pos = (target_ids == MASK_ID) if target_mask_pos is None else target_mask_pos.bool()

        # Precompute c_base_prob / c_has_obs once if rich_evo_ctx needs it and not cached
        if (not syntax_only) and self.rich_evo_ctx and (c_base_prob is None or c_has_obs is None):
            assert source_ids is not None
            c_base_prob, c_has_obs = compute_clade_base_summary(
                source_ids, clade_onehot, is_identity_clade=is_identity_clade,
            )

        # 2A. Staged PhyloAxial v9 Stage 1 (pure cis-DNA syntax: ZERO outgroup A/C/G/T!)
        h_seq_out: torch.Tensor | None = None
        z_fels_out: torch.Tensor | None = None
        logL_rel_out: torch.Tensor | None = None
        m_obs_out: torch.Tensor | None = None
        fels_lrt_out: torch.Tensor | None = None
        phylo_base_ctx: torch.Tensor | None = None
        rate_ctx_9: torch.Tensor | None = None

        if use_v9_path:
            if phylo_pack is None and cached_fels is None:
                raise ValueError("PhyloAxial v9 (seq_layers>0 / phylobayes / rich_evo_ctx) requires phylo_pack")
            rate_ctx_9, phylo_base_ctx, z_fels_out, logL_rel_out, m_obs_out, fels_lrt_out = build_v9_felsenstein_features(
                target_ids,
                source_ids,
                target_species,
                phylo_pack,  # type: ignore[arg-type]
                target_mask_pos=m_pos,
                clade_id=clade_id,
                clade_onehot=clade_onehot,
                clade_dist=clade_dist,
                dist_scale=dist_scale,
                msa_drop_mask=msa_drop_mask,
                evo_ctx_drop_mask=evo_ctx_drop_mask,
                perm_bt=perm_bt,
                ug_valid_bt=ug_valid_bt,
                cached_fels=cached_fels,
                c_base_prob=c_base_prob,
                c_has_obs=c_has_obs,
                is_identity_clade=is_identity_clade,
                target_gap_free=target_gap_free,
                rich_evo_ctx=self.rich_evo_ctx,
                syntax_only=syntax_only,
            )
            if self.bounded_depth_ctx:
                rate_ctx_9, phylo_base_ctx = _bound_v9_depth(
                    rate_ctx_9, phylo_base_ctx, rich_evo_ctx=self.rich_evo_ctx,
                )

        if self.seq_layers > 0:
            assert self.rate_ctx_proj is not None and rate_ctx_9 is not None
            x = x + self.rate_ctx_proj(rate_ctx_9.to(x.dtype))
            v0_seq = None
            for sblk in self.seq_blocks:
                x, v0_seq = sblk(x, cos=cos, sin=sin, row_key_mask=row_key_mask, v0=v0_seq)
            h_seq_out = x.permute(0, 2, 1, 3).contiguous()  # (B, L, T, D)
            if syntax_only:
                return h_seq_out

        # 2B. Source clade encoding + co-evolution CladeRowBlocks + 2-stage CladeKVBank (or Shared-KV cache)
        if source_cache is not None:
            kv_stages = source_cache["kv_stages"]  # type: ignore[assignment]
            clade_present = source_cache["clade_present"]  # type: ignore[assignment]
            clade_has_base = source_cache.get("clade_has_base")
            if clade_present.shape[0] == 1 and b > 1:
                clade_present = clade_present.expand(b, -1)
            # Keep kv_stages & clade_has_base at B_src=1 so CladeCrossAttention activates Shared-KV GEMM!
        else:
            assert source_ids is not None
            kv_stages, clade_present, clade_has_base = self._encode_clades_and_kv(
                source_ids, clade_id, clade_onehot, in_clade_dist, in_clade_min_dist, dist_scale,
                is_identity_clade=is_identity_clade, return_has_base=True,
            )

        # 3. Target-to-Clade distances, gap-invariant window + ±10 bp flank homology, and evolutionary context
        tc_dist = clade_dist[target_species]  # (B, T, C)
        tc_local, tc_flank = build_target_clade_local_homology(
            target_ids, source_ids, clade_onehot, target_mask_pos=m_pos,
            perm_bt=perm_bt, ug_valid_bt=ug_valid_bt,
            c_base_prob=c_base_prob, c_has_obs=c_has_obs,
            is_identity_clade=is_identity_clade, target_gap_free=target_gap_free,
        )  # (B, T, C, 2), (B, L, T, C, 2)

        target_clades = clade_id[target_species]  # (B, T)
        own_clade = F.one_hot(target_clades, num_classes=c).bool()  # (B, T, C)

        if self.rich_evo_ctx:
            assert c_base_prob is not None and c_has_obs is not None
            allow_tc_q = (~own_clade) & clade_present[:, None, :]
            if msa_drop_mask is not None:
                allow_tc_q = allow_tc_q & (~msa_drop_mask.to(device=device, dtype=torch.bool)).view(b, 1, 1)
            tc_out_qual = compute_clade_outgroup_quality(c_base_prob, c_has_obs, allow_tc_q)
            tc_local = torch.cat([tc_local, tc_out_qual], dim=-1)  # (B, T, C, 4)

        if self.seq_layers > 0:
            assert self.phylo_ctx_proj is not None and phylo_base_ctx is not None
            x = x + self.phylo_ctx_proj(phylo_base_ctx.to(x.dtype))
        elif self.evo_ctx_proj is not None:
            if use_v9_path:
                assert rate_ctx_9 is not None and phylo_base_ctx is not None
                evo_ctx = torch.cat([phylo_base_ctx[..., :4], rate_ctx_9, phylo_base_ctx[..., 4:]], dim=-1)
            elif self.evo_ctx_version >= 3:
                if phylo_pack is None and cached_fels is None:
                    raise ValueError("evo_ctx_version>=3 requires phylo_pack (pass tree_nwk_path or pairwise to pack_clade_tensors)")
                need_res = bool(return_fels_res or self.fels_logit_residual)
                evo_out = build_felsenstein_evo_ctx(
                    target_ids,
                    source_ids,
                    target_species,
                    phylo_pack,  # type: ignore[arg-type]
                    target_mask_pos=m_pos,
                    clade_id=clade_id,
                    msa_drop_mask=msa_drop_mask,
                    evo_ctx_drop_mask=evo_ctx_drop_mask,
                    perm_bt=perm_bt,
                    ug_valid_bt=ug_valid_bt,
                    cached_fels=cached_fels,
                    target_gap_free=target_gap_free,
                    return_residual=need_res,
                    version=self.evo_ctx_version,
                )
                if need_res:
                    evo_ctx, z_fels_out, m_obs_out, fels_lrt_out = evo_out  # type: ignore[misc]
                else:
                    evo_ctx = evo_out  # type: ignore[assignment]
            else:
                src_for_evo = source_ids
                if src_for_evo is None and source_cache is not None and source_cache["source_ids"] is not None:
                    src_for_evo = source_cache["source_ids"]  # type: ignore[assignment]
                    if src_for_evo.shape[0] == 1 and b > 1:
                        src_for_evo = src_for_evo.expand(b, -1, -1)
                assert src_for_evo is not None
                evo_ctx = build_clade_evo_ctx(
                    target_ids,
                    src_for_evo,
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
                    version=self.evo_ctx_version,
                    target_gap_free=target_gap_free,
                )  # (B, T, L, 9 or 17)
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

        cross_mask_bias = (
            torch.zeros(safe_allowed.shape, dtype=compute_dtype, device=device)
            .masked_fill_(~safe_allowed, float("-inf"))
            .unsqueeze(2)
        )  # (B, 1_or_L, 1, T, C)
        has_any_key = has_any_bool.to(compute_dtype)

        # Hoist repeated layer-invariant casts and FIRE fixed log1p basis out of the Stage-2 loop
        tc_flank_d = tc_flank.to(compute_dtype)
        precomp_d = (tc_dist.float() / float(dist_scale)).clamp(min=0.0)
        precomp_log3 = (
            torch.stack([torch.log1p(0.5 * precomp_d), torch.log1p(2.0 * precomp_d), torch.log1p(10.0 * precomp_d)], dim=-1)
            if self.fire_mode == "log" else None
        )
        clade_is_gap = (
            (~clade_has_base).to(compute_dtype)
            if (self.rich_evo_ctx and clade_has_base is not None)
            else None
        )

        mid_layer = max(1, self.layers // 2)
        v0 = None  # Fresh value residual reset at Stage 2 entry!
        for idx, blk in enumerate(self.blocks):
            k_st, v_st = kv_stages[0 if (len(kv_stages) == 1 or idx < mid_layer) else 1]
            x, v0 = blk(
                x,
                k_st,
                v_st,
                tc_dist,
                tc_local,
                tc_flank_d,
                cos=cos,
                sin=sin,
                row_key_mask=row_key_mask,
                cross_mask_bias=cross_mask_bias,
                has_any_key=has_any_key,
                v0=v0,
                dist_scale=dist_scale,
                precomp_d=precomp_d,
                precomp_log3=precomp_log3,
                clade_is_gap=clade_is_gap,
            )
        h_out = x.permute(0, 2, 1, 3).contiguous()  # (B, L, T, D)
        if use_v9_path and (return_fels_res or self.seq_layers > 0 or self.phylobayes):
            return h_out, h_seq_out, z_fels_out, logL_rel_out, m_obs_out, fels_lrt_out
        if return_fels_res:
            return h_out, z_fels_out, m_obs_out, fels_lrt_out
        return h_out

    def forward_with_source_cache(
        self,
        target_ids: torch.Tensor,          # (B_mut, L, 1)
        target_species: torch.Tensor,      # (B_mut, 1)
        source_cache: dict[str, object],
        *,
        target_mask_pos: torch.Tensor | None = None,
        target_stats: torch.Tensor | None = None,
        msa_drop_mask: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
        query_target: int = 0,
        return_neutral: bool = False,
        target_gap_free: bool = False,
        syntax_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Fast target-only forward reusing ``encode_source_context()`` for Jacobian / dense scans."""
        cached_q = source_cache.get("query_species")
        if cached_q is not None and (not torch.compiler.is_compiling()) and (target_species != int(cached_q)).any():  # type: ignore[arg-type]
            raise ValueError(
                f"source_cache was precomputed for query_species={cached_q}, "
                f"got mismatched target_species={target_species.unique().tolist()}"
            )
        return self.forward(
            target_ids,
            None,
            target_species,
            source_cache["clade_id"],        # type: ignore[arg-type]
            source_cache["clade_onehot"],    # type: ignore[arg-type]
            torch.zeros(0, device=target_ids.device),
            source_cache["clade_dist"],      # type: ignore[arg-type]
            phylo_pack=source_cache["phylo_pack"],  # type: ignore[arg-type]
            target_mask_pos=target_mask_pos,
            target_stats=target_stats,
            msa_drop_mask=msa_drop_mask,
            dist_scale=float(source_cache["dist_scale"]),  # type: ignore[arg-type]
            query_pos=query_pos,
            query_target=query_target,
            return_neutral=return_neutral,
            source_cache=source_cache,
            is_identity_clade=bool(source_cache.get("is_identity_clade", False)),
            target_gap_free=target_gap_free,
            syntax_only=syntax_only,
        )

    def forward_neutral(
        self,
        seq_ids: torch.Tensor,
        target_stats: torch.Tensor | None = None,
        *,
        mask_sel: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
        query_target: int = 0,
        target_gap_free: bool = False,
    ) -> torch.Tensor:
        """Compute hollow 7-mer neutral mutability logits (single lightweight pass, 0 leak)."""
        if self.neutral_head is None:
            raise RuntimeError("This checkpoint was built without neutral_head=True")
        logits = self.neutral_head(seq_ids, target_stats=target_stats, target_gap_free=target_gap_free)  # (B, L, T, VOCAB)
        if mask_sel is not None:
            return logits[mask_sel]
        if query_pos is not None:
            batch_idx = torch.arange(logits.shape[0], device=logits.device)
            return logits[batch_idx, query_pos, query_target]
        return logits

    def _select_pos(
        self,
        x: torch.Tensor | None,
        mask_sel: torch.Tensor | None,
        query_pos: torch.Tensor | None,
        query_target: int,
    ) -> torch.Tensor | None:
        if x is None:
            return None
        if mask_sel is not None:
            return x[mask_sel]
        if query_pos is not None:
            batch_idx = torch.arange(x.shape[0], device=x.device)
            return x[batch_idx, query_pos, query_target]
        return x

    def forward(
        self,
        target_ids: torch.Tensor,
        source_ids: torch.Tensor | None,
        target_species: torch.Tensor,
        clade_id: torch.Tensor,
        clade_onehot: torch.Tensor,
        in_clade_dist: torch.Tensor,
        clade_dist: torch.Tensor,
        *,
        in_clade_min_dist: torch.Tensor | None = None,
        phylo_pack: dict[str, object] | None = None,
        target_mask_pos: torch.Tensor | None = None,
        target_stats: torch.Tensor | None = None,
        msa_drop_mask: torch.Tensor | None = None,
        evo_ctx_drop_mask: torch.Tensor | None = None,
        dist_scale: float = DEFAULT_DIST_SCALE,
        mask_sel: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
        query_target: int = 0,
        return_neutral: bool = False,
        return_fels_lrt: bool = False,
        return_seq_aux: bool = False,
        syntax_only: bool = False,
        neutral_seq_ids: torch.Tensor | None = None,
        neutral_mask_sel: torch.Tensor | None = None,
        source_cache: dict[str, object] | None = None,
        precomputed_fels: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        is_identity_clade: bool = False,
        target_gap_free: bool = False,
    ) -> torch.Tensor | tuple:
        if syntax_only and self.seq_layers <= 0:
            raise ValueError("syntax_only=True requires seq_layers > 0")
        use_v9_path = bool(self.seq_layers > 0 or self.phylobayes or self.rich_evo_ctx)
        need_fels_out = bool(self.fels_logit_residual or return_fels_lrt)
        fh_out = self.forward_hidden(
            target_ids,
            source_ids,
            target_species,
            clade_id,
            clade_onehot,
            in_clade_dist,
            clade_dist,
            in_clade_min_dist=in_clade_min_dist,
            phylo_pack=phylo_pack,
            target_mask_pos=target_mask_pos,
            target_stats=target_stats,
            msa_drop_mask=msa_drop_mask,
            evo_ctx_drop_mask=evo_ctx_drop_mask,
            dist_scale=dist_scale,
            source_cache=source_cache,
            precomputed_fels=precomputed_fels,
            is_identity_clade=is_identity_clade,
            target_gap_free=target_gap_free,
            return_fels_res=need_fels_out,
            syntax_only=syntax_only,
        )

        # Compute hollow 7-mer neutral head once whenever requested or needed for de-neutralized Stage-1 head
        need_seq_head = bool(self.seq_layers > 0 and (syntax_only or return_seq_aux))
        n_logits_full: torch.Tensor | None = None
        if self.neutral_head is not None and (return_neutral or need_seq_head):
            n_seq = target_ids if neutral_seq_ids is None else neutral_seq_ids
            n_logits_full = self.neutral_head(n_seq, target_stats=target_stats, target_gap_free=target_gap_free)

        def _format_n_logits() -> torch.Tensor | None:
            if n_logits_full is None:
                return None
            if neutral_mask_sel is not None:
                return n_logits_full[neutral_mask_sel]
            if query_pos is not None:
                batch_idx = torch.arange(n_logits_full.shape[0], device=n_logits_full.device)
                return n_logits_full[batch_idx, query_pos, query_target]
            return n_logits_full

        def _compute_seq_logits(h_seq_t: torch.Tensor) -> torch.Tensor:
            assert self.seq_norm is not None and self.head_seq is not None
            h_s = self._select_pos(h_seq_t, mask_sel, query_pos, query_target)
            assert h_s is not None
            logits_seq = self.head_seq(self.seq_norm(h_s))
            if n_logits_full is not None:
                n_s = self._select_pos(n_logits_full, mask_sel, query_pos, query_target)
                assert n_s is not None
                z_neu4 = n_s[..., 1:5].detach().float()
                z_neu4 = z_neu4 - z_neu4.mean(dim=-1, keepdim=True)
                logits_seq = logits_seq.clone()
                logits_seq[..., 1:5] = logits_seq[..., 1:5] + z_neu4.to(logits_seq.dtype)
            return logits_seq

        if syntax_only:
            assert isinstance(fh_out, torch.Tensor)
            logits_seq = _compute_seq_logits(fh_out)
            if return_neutral:
                return logits_seq, _format_n_logits()
            return logits_seq

        h_seq: torch.Tensor | None = None
        logL_rel: torch.Tensor | None = None
        if use_v9_path and (need_fels_out or self.seq_layers > 0 or self.phylobayes):
            h, h_seq, z_fels, logL_rel, m_obs, fels_lrt = fh_out  # type: ignore[misc]
        elif need_fels_out:
            h, z_fels, m_obs, fels_lrt = fh_out  # type: ignore[misc]
        else:
            h = fh_out  # type: ignore[assignment]
            z_fels, m_obs, fels_lrt = None, None, None

        h_sel = self._select_pos(h, mask_sel, query_pos, query_target)
        assert h_sel is not None
        h_norm = self.norm(h_sel)
        main_logits = self.head(h_norm)
        zf_s = self._select_pos(z_fels, mask_sel, query_pos, query_target)
        ll_s = self._select_pos(logL_rel, mask_sel, query_pos, query_target)
        mo_s = self._select_pos(m_obs, mask_sel, query_pos, query_target)

        if self.fels_beta_proj is not None and mo_s is not None:
            beta = F.softplus(self.fels_beta_proj(h_norm).float())
            if self.rate_prior_proj is not None and ll_s is not None:
                # PhyloBayes contextual rate prior pi_k(h_norm) over K rates (zero-init -> uniform Felsenstein)
                log_pi = F.log_softmax(self.rate_prior_proj(h_norm).float(), dim=-1).unsqueeze(-1)
                log_post_raw = torch.logsumexp(log_pi + ll_s.float(), dim=-2)
                log_post = F.log_softmax(log_post_raw, dim=-1).clamp(min=-25.0, max=0.0)
                z_pb = log_post - log_post.mean(dim=-1, keepdim=True)
                delta = (beta * mo_s.float() * z_pb).to(main_logits.dtype)
            elif zf_s is not None:
                delta = (beta * mo_s.float() * zf_s.float()).to(main_logits.dtype)
            else:
                delta = None
            if delta is not None:
                main_logits = main_logits.clone()
                main_logits[..., 1:5] = main_logits[..., 1:5] + delta

        n_logits = _format_n_logits() if return_neutral else None
        if return_seq_aux:
            assert h_seq is not None, "return_seq_aux=True requires seq_layers > 0"
            logits_seq = _compute_seq_logits(h_seq)
            return main_logits, n_logits, (fels_lrt if return_fels_lrt else None), logits_seq

        if not return_neutral:
            return (main_logits, fels_lrt) if return_fels_lrt else main_logits
        return (main_logits, n_logits, fels_lrt) if return_fels_lrt else (main_logits, n_logits)


def is_clade_axial_checkpoint(model_path: Path) -> bool:
    """Return True if sibling ``config.json`` declares ``arch`` in ``('clade_axial', 'dual_phylo_axial')``."""
    cfg_path = Path(model_path).parent / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        return json.loads(cfg_path.read_text()).get("arch") in ("clade_axial", "dual_phylo_axial")
    except Exception:
        return False


def load_clade_axial(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    """Load a trained ``CladeAxialMSA`` or ``DualTowerPhyloAxial`` checkpoint and its config dict."""
    cfg = json.loads((Path(ckpt_path).parent / "config.json").read_text())
    if cfg.get("arch") == "dual_phylo_axial":
        from metazoangpn.models.dual_phylo_axial import load_dual_phylo_axial

        return load_dual_phylo_axial(ckpt_path, cfg, device)
    # Backward compatibility: pre-v7.1 checkpoints trained on 6-rate LEGACY_FELS_RATES without fels_logit_residual
    fels_rates_cfg = cfg.get("fels_rates")
    fels_n_rates = len(fels_rates_cfg) if fels_rates_cfg is not None else len(LEGACY_FELS_RATES)
    model = CladeAxialMSA(
        dim=int(cfg.get("dim", 512)),
        heads=int(cfg.get("heads", 8)),
        layers=int(cfg.get("layers", 8)),
        ffn=int(cfg.get("ffn", 1408)),
        cross_heads=cfg.get("cross_heads"),
        d_src=int(cfg.get("d_src", 192)),
        src_conv_blocks=int(cfg.get("src_conv_blocks", 2)),
        tgt_conv_blocks=int(cfg.get("tgt_conv_blocks", 1)),
        clade_row_layers=int(cfg.get("clade_row_layers", 0)),
        pool_heads=int(cfg.get("pool_heads", 4)),
        stats_dim=int(cfg.get("stats_dim", 0)),
        stats_dropout=0.0,
        multiscale_rope=bool(cfg.get("multiscale_rope", True)),
        own_clade_mask_mode=str(cfg.get("own_clade_mask_mode", "all_pos")),
        clade_evo_ctx=bool(cfg.get("clade_evo_ctx", True)),
        evo_ctx_version=int(cfg.get("evo_ctx_version", 1)),
        fels_n_rates=fels_n_rates,
        fels_logit_residual=bool(cfg.get("fels_logit_residual", False)),
        col_prior=float(cfg.get("col_prior", 0.25)),
        fire_mode=str(cfg.get("fire_mode", "linear_log")),
        use_target_gap_proj=bool(cfg.get("use_target_gap_proj", True)),
        neutral_head=bool(cfg.get("neutral_head", False)),
        neutral_window_comp=bool(cfg.get("neutral_window_comp", False)),
        row_gate=bool(cfg.get("row_gate", True)),
        value_residual=bool(cfg.get("value_residual", True)),
        diff_cross=bool(cfg.get("diff_cross", True)),
        seq_layers=int(cfg.get("seq_layers", 0)),
        phylobayes=bool(cfg.get("phylobayes", False)),
        rich_evo_ctx=bool(cfg.get("rich_evo_ctx", False)),
        bounded_depth_ctx=bool(cfg.get("bounded_depth_ctx", False)),
    )
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval().to(device)
    return model, cfg

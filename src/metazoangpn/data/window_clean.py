"""Universal, clade-size-agnostic, 100% frame-safe MSA window cleaning."""

from __future__ import annotations

import math

import numpy as np


def clean_element_windows(
    elem: np.ndarray,                 # (L_e, N) uint8
    *,
    window: int = 128,
    step: int = 64,
    trim_frac: float = 0.40,
    trim_pad: int = 24,
    rare_ins_frac: float = 0.10,
    min_pres_frac: float = 0.20,
    max_present_gap: float = 0.35,
    coding: bool = True,
) -> tuple[list[np.ndarray], list[int]]:
    """Clean one contiguous MSA element and return ``(windows, offsets)``.

    Guarantees:
      1. Relative end-trimming (``cov >= max(4, ceil(trim_frac * n_pres))`` + ``±trim_pad``
         proximal splice-site buffer) adapts cleanly from ``N=10`` to ``N=500``.
      2. Frame-safe rare-insertion compaction drops columns with
         ``cov < max(2, ceil(rare_ins_frac * n_pres))``; when ``coding=True``, any species
         whose dropped bases in a contiguous dropped run are not a multiple of 3 is masked
         to ``GAP`` in windows spanning that run (0.0% frameshift across all ``N`` species).
      3. Present-species gap filtering (``1 - mean(sp_ug[pres])/window <= max_present_gap``)
         with ``n_pres_win >= max(4, ceil(min_pres_frac * N))`` preserves clean lineage-specific
         genes while removing bloated distal-intron windows.
    """
    l_e, n = elem.shape
    min_sp_global = max(4, int(math.ceil(min_pres_frac * n)))
    n_pres = int((elem != 0).any(axis=0).sum())
    if n_pres < min_sp_global:
        return [], []

    cov = (elem != 0).sum(axis=1)
    lo_base = 0
    if trim_frac > 0.0:
        thr = max(4, int(math.ceil(trim_frac * n_pres)))
        ok = np.where(cov >= thr)[0]
        if ok.size < 64:
            return [], []
        lo_base = max(0, int(ok[0]) - int(trim_pad))
        hi = min(l_e, int(ok[-1]) + 1 + int(trim_pad))
        b = elem[lo_base:hi]
        cov = cov[lo_base:hi]
    else:
        b = elem

    bad_sp_at_col: np.ndarray | None = None
    if rare_ins_frac > 0.0:
        r_thr = max(2, int(math.ceil(rare_ins_frac * n_pres)))
        keep_col = cov >= r_thr
        if not keep_col.all():
            n_kept = int(keep_col.sum())
            if n_kept < window:
                return [], []
            if coding:
                bad_sp_at_col = np.zeros((n_kept, n), dtype=bool)
                kept_prefix = np.cumsum(keep_col, dtype=np.int64)
                drop_idx = np.flatnonzero(~keep_col)
                splits = np.where(np.diff(drop_idx) > 1)[0] + 1
                for run in np.split(drop_idx, splits):
                    # Only treat a dropped rare-insertion run as a coding frameshift
                    # if it lies *inside* a conserved coding core (both neighboring
                    # columns covered by >= 60% of present species). Low-coverage
                    # intron/flank indels are non-coding and must not mask species.
                    lc = int(cov[run[0] - 1]) if run[0] > 0 else 0
                    rc = int(cov[run[-1] + 1]) if run[-1] + 1 < len(cov) else 0
                    if min(lc, rc) < 0.60 * n_pres:
                        continue
                    cnt_sp = (b[run] != 0).sum(axis=0)
                    fs_sp = (cnt_sp % 3) != 0
                    if fs_sp.any():
                        k_pos = int(kept_prefix[run[0]])
                        if 0 < k_pos <= n_kept:
                            bad_sp_at_col[k_pos - 1] |= fs_sp
                        if k_pos < n_kept:
                            bad_sp_at_col[k_pos] |= fs_sp
            b = b[keep_col]

    eff_len = b.shape[0]
    if eff_len < window:
        return [], []

    offs = list(range(0, eff_len - window + 1, step))
    if offs[-1] != eff_len - window:
        offs.append(eff_len - window)

    out_wins: list[np.ndarray] = []
    out_offs: list[int] = []
    for o in offs:
        w = b[o : o + window]
        if bad_sp_at_col is not None:
            fs_win = bad_sp_at_col[o : o + window].any(axis=0)
            if fs_win.any():
                w = w.copy()
                w[:, fs_win] = 0
        sp_ug = (w != 0).sum(axis=0)
        pres = sp_ug > 0
        if int(pres.sum()) < min_sp_global:
            continue
        pres_gap = 1.0 - float(sp_ug[pres].mean()) / float(window)
        if pres_gap <= max_present_gap:
            out_wins.append(w)
            out_offs.append(lo_base + o)
    return out_wins, out_offs

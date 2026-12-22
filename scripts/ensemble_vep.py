"""Fuse calibrated VEP scores across multiple clade panels (e.g. 3-Panel).

For each variant, averages only across panels where ``ref_match == True`` and
``score`` is finite, skipping panels without coverage cleanly.  Supports plain
mean fusion or per-panel z-score standardization before averaging.

Example:
    python scripts/ensemble_vep.py \
      --inputs Mammalia50=m.parquet Amniota50=a.parquet Gnathostomata50=g.parquet \
      --mode mean \
      --out merged.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def fuse_panel_scores(
    score_mat: np.ndarray,
    valid_mat: np.ndarray,
    mode: str = "mean",
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse ``(N, P)`` panel scores over valid ``(N, P)`` boolean mask.

    Returns ``(fused_score, n_panels_valid)``.
    """
    n, p = score_mat.shape
    work = score_mat.astype(np.float64).copy()
    mask = valid_mat & np.isfinite(work)
    if mode == "zscore":
        for j in range(p):
            col = work[mask[:, j], j]
            if col.size > 1:
                std = float(col.std())
                if std > 1e-8:
                    work[:, j] = (work[:, j] - float(col.mean())) / std
                else:
                    work[:, j] = work[:, j] - float(col.mean())
            elif col.size == 1:
                work[:, j] = work[:, j] - float(col.mean())
    w = np.ones(p, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_mat = mask * w[None, :]
    denom = w_mat.sum(axis=1)
    num = np.where(mask, work, 0.0) * w[None, :]
    fused = np.divide(num.sum(axis=1), denom, out=np.full(n, np.nan), where=denom > 0)
    return fused, mask.sum(axis=1).astype(np.int32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="name=path.parquet entries")
    parser.add_argument("--score-col", default="score")
    parser.add_argument("--mode", choices=("mean", "zscore"), default="mean")
    parser.add_argument("--weights", type=float, nargs="+", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    names, frames = [], []
    for item in args.inputs:
        if "=" not in item:
            raise ValueError(f"Expected name=path, got {item!r}")
        name, path = item.split("=", 1)
        names.append(name)
        frames.append(pd.read_parquet(path))

    base = frames[0]
    n = len(base)
    p = len(frames)
    for name, df in zip(names, frames):
        if len(df) != n:
            raise ValueError(f"Panel {name} has {len(df)} rows != {n}")

    score_mat = np.column_stack([df[args.score_col].to_numpy(dtype=np.float64) for df in frames])
    valid_mat = np.column_stack([
        (df["ref_match"].to_numpy(dtype=bool) if "ref_match" in df.columns else np.ones(n, dtype=bool))
        for df in frames
    ])
    fused, n_valid = fuse_panel_scores(score_mat, valid_mat, mode=args.mode, weights=args.weights)

    out_cols = [c for c in ("dataset", "chrom", "pos", "ref", "alt", "label", "consequence") if c in base.columns]
    out = base[out_cols].copy()
    out["score"] = fused
    out["ref_match"] = n_valid > 0
    out["n_panels_valid"] = n_valid
    for name, df in zip(names, frames):
        out[f"score_{name}"] = df[args.score_col].to_numpy(dtype=np.float64)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(
        f"wrote {args.out}: rows={n} valid={int((n_valid > 0).sum())} "
        f"mean_panels={n_valid[n_valid > 0].mean() if (n_valid > 0).any() else 0:.2f}/{p}"
    )


if __name__ == "__main__":
    main()

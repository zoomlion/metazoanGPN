"""Compare our scores with the benchmark baselines on identical variants.

The baseline parquets shipped with each dataset are row-aligned to the
dataset's ``test.parquet``, so everything is joined on the row index of the
scored frame (which preserves the original row order).

Example
-------
    python benchmark/scripts/eval_taxon_scores.py \
      --scored benchmark/results/axial/flybase_lethal__amniota_n1.parquet \
      --baselines benchmark/data/raw/songlab/flybase_lethal/predictions \
      --out benchmark/results/axial/flybase_lethal__amniota_n1_metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inverse, weights=ranks) / counts)[inverse]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(-s, kind="mergesort")
    y2 = y[order]
    tp = np.cumsum(y2)
    precision = tp / np.arange(1, len(y2) + 1)
    n_pos = int(y2.sum())
    return float(precision[y2 == 1].mean()) if n_pos else float("nan")


def bootstrap(y: np.ndarray, s: np.ndarray, n: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    aucs, aps = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        aucs.append(auroc(y[idx], s[idx]))
        aps.append(average_precision(y[idx], s[idx]))
    return {
        "auroc_ci": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "auprc_ci": [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--consequence", default=None)
    args = parser.parse_args()

    frame = pd.read_parquet(args.scored)
    n_rows = len(frame)
    label_col = "label" if "label" in frame.columns else "y"
    # sign conventions: LLR models score lower = more deleterious (the repo's
    # gnomAD pipeline uses -score for LLR, +score for phyloP/phastCons)
    NEGATIVE = {"axial_n1", "GPN-Star"}
    data: dict[str, np.ndarray] = {
        "label": frame[label_col].astype(int).to_numpy(),
        "axial_n1": -frame["llr"].to_numpy() if "llr" in frame.columns else np.full(n_rows, np.nan),
    }
    for path in sorted(args.baselines.glob("*.parquet")):
        pred = pd.read_parquet(path)
        if len(pred) != n_rows:
            print(f"skip {path.name}: {len(pred)} rows vs {n_rows}")
            continue
        score = pred["score"].to_numpy()
        data[path.stem] = -score if path.stem in NEGATIVE else score

    mask = np.ones(n_rows, dtype=bool)
    for name, value in data.items():
        mask &= np.isfinite(value)
    if args.consequence and "consequence" in frame.columns:
        mask &= (frame["consequence"] == args.consequence).to_numpy()

    y = data["label"][mask]
    results = {
        "n": int(mask.sum()),
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
        "consequence": args.consequence or "all",
    }
    for name, value in data.items():
        if name == "label":
            continue
        s = value[mask]
        entry = {"auroc": auroc(y, s), "auprc": average_precision(y, s)}
        if args.bootstrap:
            entry.update(bootstrap(y, s, args.bootstrap))
        results[name] = entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

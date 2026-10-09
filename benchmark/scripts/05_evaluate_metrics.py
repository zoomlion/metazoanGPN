"""AUROC / AUPRC with bootstrap CI for our model and the official baselines.

Primary metric uses held-out (validation) CNE elements; the all-CNE numbers are
reported as a secondary, potentially optimistic view. Score sign convention:
LLR predictors enter as -score (more negative = more constrained); phyloP and
phastCons enter as +score.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

BENCH = Path(__file__).resolve().parents[1]
CLADE = os.environ.get("GPN_CLADE", "Gnathostomata")
RAW = BENCH / "data/raw/songlab"
INTERIM = BENCH / "data/interim" / CLADE / "variants_in_cne"
SCORES = BENCH / "results" / CLADE / "scores"
METRICS = BENCH / "results" / CLADE / "metrics"

PREDICTORS = {
    "ours": ("ours_llr", -1.0),
    "official_v100": ("official_llr", -1.0),
    "phyloP100": ("phylop", 1.0),
    "phastCons100": ("phastcons", 1.0),
}


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    cumulative = np.concatenate([[0], np.cumsum(counts)])[:-1]
    average_rank = cumulative + (counts + 1) / 2.0
    ranks = average_rank[inverse]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    return float(precision[y == 1].mean())


def bootstrap(y: np.ndarray, s: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        index = rng.integers(0, len(y), len(y))
        if y[index].sum() in (0, len(index)):
            continue
        values.append(auroc(y[index], s[index]))
    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def attach_predictors(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    ours = pd.read_parquet(SCORES / f"{name}__ours.parquet")["score"].to_numpy()
    assert len(ours) == len(frame), f"{name}: score/input length mismatch"
    frame = frame.copy()
    frame["ours_llr"] = ours
    repo = RAW / name
    official = repo / "predictions/GPN-Star-V100.parquet"
    if official.exists():
        frame["official_llr"] = pd.read_parquet(official)["score"].to_numpy()[frame["row_id"].to_numpy()]
    for column, filename in (("phylop", "PhyloP-V100.parquet"), ("phastcons", "PhastCons-V100.parquet")):
        path = repo / "predictions" / filename
        if path.exists():
            frame[column] = pd.read_parquet(path)["score"].to_numpy()[frame["row_id"].to_numpy()]
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=["gnomad_balanced"])
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    METRICS.mkdir(parents=True, exist_ok=True)
    rows = []

    for name in args.datasets:
        path = INTERIM / f"{name}.parquet"
        if not path.exists():
            print(f"skip {name}: no in-CNE table")
            continue
        frame = attach_predictors(name, pd.read_parquet(path))
        report: dict[str, object] = {"dataset": name, "n_in_cne": int(len(frame)), "predictors": {}}
        for subset_name, subset in (("held_out", frame[frame.split == "validation"]), ("all_cne", frame)):
            y = subset["y"].to_numpy()
            if len(subset) == 0 or y.sum() < 20 or (len(y) - y.sum()) < 20:
                report["predictors"].setdefault("subsets", {})[subset_name] = {
                    "n": int(len(subset)), "n_pos": int(y.sum()), "note": "too few samples for AUROC"
                }
                continue
            for predictor, (column, sign) in PREDICTORS.items():
                if column not in subset.columns:
                    continue
                scores = sign * subset[column].to_numpy(float)
                mask = np.isfinite(scores)
                a = auroc(y[mask], scores[mask])
                ap = average_precision(y[mask], scores[mask])
                low, high = bootstrap(y[mask], scores[mask], args.n_boot, seed=42)
                entry = {
                    "auroc": round(a, 4), "auroc_ci": [round(low, 4), round(high, 4)],
                    "auprc": round(ap, 4), "n": int(mask.sum()), "n_pos": int(y[mask].sum()),
                }
                report["predictors"].setdefault(predictor, {})[subset_name] = entry
                rows.append({"dataset": name, "subset": subset_name, "predictor": predictor, **entry})
        (METRICS / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))

    if rows:
        summary = pd.DataFrame(rows)
        summary.to_csv(METRICS / "summary.csv", index=False)


if __name__ == "__main__":
    main()

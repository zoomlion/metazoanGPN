"""Build the master gnomAD comparison table and metrics.

Joins the benchmark labels with the official GPN-Star V100, phyloP100,
phastCons100 and our Axial VEP scores on the same in-CNE variants.  The output
parquet is the durable record used for all later comparisons; the raw 12M-row
prediction files are only needed to regenerate it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BENCH = Path(__file__).resolve().parents[1]


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y)
    score = np.asarray(score)
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inverse, weights=ranks) / counts)[inverse]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y)
    score = np.asarray(score)
    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    return float(precision[y == 1].mean())


def load_prediction(raw_dir: Path, dataset: str, filename: str, row_id: np.ndarray) -> np.ndarray:
    scores = pd.read_parquet(raw_dir / dataset / "predictions" / filename)["score"].to_numpy()
    return scores[row_id]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clade", default="Gnathostomata")
    parser.add_argument("--dataset", default="gnomad_balanced")
    parser.add_argument("--gnatho", type=Path, default=BENCH / "results/axial/gnomad_balanced__gnatho.parquet")
    parser.add_argument("--amniota", type=Path, default=BENCH / "results/axial/gnomad_balanced__amniota.parquet")
    parser.add_argument("--multi4", type=Path, default=None,
        help="optional multi-panel Axial scores to include")
    parser.add_argument("--out-dir", type=Path, default=BENCH / "results/comparison")
    args = parser.parse_args()

    variants = pd.read_parquet(
        BENCH / "data/interim" / args.clade / "variants_in_cne" / f"{args.dataset}.parquet"
    ).reset_index(drop=True)
    row_id = variants["row_id"].to_numpy()
    raw_dir = BENCH / "data/raw/songlab"

    gnatho = pd.read_parquet(args.gnatho).reset_index(drop=True)
    amniota = pd.read_parquet(args.amniota).reset_index(drop=True)
    if not (len(variants) == len(gnatho) == len(amniota)):
        raise SystemExit("variant/score row counts differ")
    for name, frame in (("gnatho", gnatho), ("amniota", amniota)):
        if not (frame["chrom"].astype(str).to_numpy() == variants["chrom"].astype(str).to_numpy()).all():
            raise SystemExit(f"{name} chrom order differs from variants")
        if not (frame["pos"].to_numpy() == variants["pos"].to_numpy()).all():
            raise SystemExit(f"{name} pos order differs from variants")

    frame = variants[["row_id", "chrom", "pos", "ref", "alt", "y", "split"]].copy()
    frame["official_v100"] = load_prediction(raw_dir, args.dataset, "GPN-Star-V100.parquet", row_id)
    frame["phylop100"] = load_prediction(raw_dir, args.dataset, "PhyloP-V100.parquet", row_id)
    frame["phastcons100"] = load_prediction(raw_dir, args.dataset, "PhastCons-V100.parquet", row_id)
    frame["axial_gnatho"] = gnatho["score"].to_numpy()
    frame["gnatho_ref_match"] = gnatho["ref_match"].to_numpy().astype(bool)
    frame["axial_amniota"] = amniota["score"].to_numpy()
    frame["amniota_ref_match"] = amniota["ref_match"].to_numpy().astype(bool)
    if args.multi4 is not None:
        multi4 = pd.read_parquet(args.multi4).reset_index(drop=True)
        if not (len(variants) == len(multi4)):
            raise SystemExit("variant/multi4 row counts differ")
        if not (multi4["pos"].to_numpy() == variants["pos"].to_numpy()).all():
            raise SystemExit("multi4 pos order differs from variants")
        frame["axial_multi4"] = multi4["score"].to_numpy()
        frame["multi4_ref_match"] = multi4["ref_match"].to_numpy().astype(bool)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.out_dir / f"{args.dataset}.parquet"
    frame.to_parquet(table_path, index=False)

    y = frame["y"].to_numpy().astype(int)
    held = (frame["split"] == "validation").to_numpy()
    ref_ok = frame["amniota_ref_match"].to_numpy() & frame["gnatho_ref_match"].to_numpy()
    models = {
        "official_v100": ("official_v100", -1.0),
        "phyloP100": ("phylop100", 1.0),
        "phastCons100": ("phastcons100", 1.0),
        "axial_gnatho": ("axial_gnatho", -1.0),
        "axial_amniota": ("axial_amniota", -1.0),
    }
    if args.multi4 is not None:
        models["axial_multi4"] = ("axial_multi4", -1.0)
    subsets = {
        "all_cne": np.ones(len(frame), dtype=bool),
        "held_out": held,
        "ref_ok": ref_ok,
        "ref_ok_held_out": ref_ok & held,
    }
    metrics: dict[str, object] = {
        "dataset": args.dataset,
        "clade": args.clade,
        "n_total": int(len(frame)),
        "n_ref_ok": int(ref_ok.sum()),
        "n_held_out": int(held.sum()),
        "n_ref_ok_held_out": int((ref_ok & held).sum()),
        "models": {},
    }
    for name, (column, sign) in models.items():
        raw_score = frame[column].to_numpy().astype(float)
        oriented = sign * raw_score
        entry = {}
        for subset_name, mask in subsets.items():
            if mask.sum() == 0 or y[mask].min() == y[mask].max():
                continue
            entry[subset_name] = {
                "n": int(mask.sum()),
                "n_pos": int(y[mask].sum()),
                "auroc": auroc(y[mask], oriented[mask]),
                "auprc": average_precision(y[mask], oriented[mask]),
                "mean_benign": float(raw_score[mask & (y == 0)].mean()),
                "mean_pathogenic": float(raw_score[mask & (y == 1)].mean()),
            }
        metrics["models"][name] = entry

    metrics_path = args.out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"wrote {table_path}")
    print(f"wrote {metrics_path}")
    for name, entry in metrics["models"].items():
        all_cne = entry.get("all_cne", {})
        print(
            name,
            "all", round(all_cne.get("auroc", float("nan")), 4),
            "held", round(entry.get("held_out", {}).get("auroc", float("nan")), 4),
            "ref_ok", round(entry.get("ref_ok", {}).get("auroc", float("nan")), 4),
        )


if __name__ == "__main__":
    main()

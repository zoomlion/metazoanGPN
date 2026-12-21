"""Collect every benchmark result in one table.

Sources
-------
``benchmark/results/axial/metrics.json``          full-set gnomAD VEP (per model)
``gnomad_holdout__<tag>.parquet``                 held-out-chromosome gnomAD VEP
``gnomad_balanced/predictions/*.parquet``         official baselines on the same rows
``curated__<tag>.json``                           ClinVar / COSMIC / UKB coding
``splice_<model>.json``                           splice-site sensitivity

Outputs ``summary.csv`` and ``SUMMARY.md`` next to the inputs.

Example
-------
    python benchmark/scripts/summarize_results.py \
      --results benchmark/results/axial --raw benchmark/data/raw/songlab \
      --holdout benchmark/data/processed/Gnathostomata/vep_inputs/gnomad_holdout.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_taxon_scores import auroc, average_precision


def official_holdout(inputs: Path, preds_dir: Path) -> dict[str, tuple[int, int, float, float]]:
    """AUROC/AUPRC of every official baseline on the holdout variants."""
    frame = pd.read_parquet(inputs)
    y = frame["y"].to_numpy().astype(int)
    out = {}
    for path in sorted(preds_dir.glob("*.parquet")):
        pred = pd.read_parquet(path)
        if len(pred) < int(frame["row_id"].max()) + 1:
            continue
        score = pred["score"].to_numpy()[frame["row_id"].to_numpy()]
        # our convention is pathogenicity = -score; annotation tracks score the other way
        if auroc(y, -score) >= auroc(y, score):
            score = -score
        out[path.stem] = (len(y), int(y.sum()), auroc(y, score), average_precision(y, score))
    return out


def our_holdout(results: Path, inputs: Path) -> dict[str, tuple[int, int, float, float]]:
    frame = pd.read_parquet(inputs)
    y = frame["y"].to_numpy().astype(int)
    out = {}
    for path in sorted(results.glob("gnomad_holdout__*.parquet")):
        pred = pd.read_parquet(path)
        if len(pred) != len(frame):
            continue
        same = (pred["chrom"].astype(str).to_numpy() == frame["chrom"].astype(str).to_numpy()) \
            & (pred["pos"].to_numpy() == frame["pos"].to_numpy()) \
            & (pred["ref"].to_numpy() == frame["ref"].to_numpy())
        if not same.all():
            print(f"skip {path.name}: rows not aligned")
            continue
        keep = pred["ref_match"].to_numpy()
        tag = path.stem.split("__", 1)[1]
        out[f"axial-{tag}"] = (int(keep.sum()), int(y[keep].sum()),
                               auroc(y[keep], -pred["score"].to_numpy()[keep]),
                               average_precision(y[keep], -pred["score"].to_numpy()[keep]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("benchmark/results/axial"))
    parser.add_argument("--raw", type=Path, default=Path("benchmark/data/raw/songlab"))
    parser.add_argument("--holdout", type=Path,
                        default=Path("benchmark/data/processed/Gnathostomata/vep_inputs/gnomad_holdout.parquet"))
    args = parser.parse_args()

    rows: list[dict] = []

    metrics = args.results / "metrics.json"
    if metrics.exists():
        for model, entry in json.loads(metrics.read_text()).items():
            for split, stats in entry.get("vep", {}).items():
                rows.append({"benchmark": f"gnomad_{split}", "method": f"axial-{model}",
                             "n": stats["n"], "n_pos": stats["n_pos"],
                             "auroc": round(stats["auroc"], 4), "auprc": round(stats["auprc"], 4)})

    if args.holdout.exists():
        for name, (n, n_pos, auc, ap) in official_holdout(args.holdout, args.raw / "gnomad_balanced/predictions").items():
            rows.append({"benchmark": "gnomad_holdout", "method": name, "n": n, "n_pos": n_pos,
                         "auroc": round(auc, 4), "auprc": round(ap, 4)})
        for name, (n, n_pos, auc, ap) in our_holdout(args.results, args.holdout).items():
            rows.append({"benchmark": "gnomad_holdout", "method": name, "n": n, "n_pos": n_pos,
                         "auroc": round(auc, 4), "auprc": round(ap, 4)})

    for path in sorted(args.results.glob("curated__*.json")):
        for entry in json.loads(path.read_text()):
            rows.append({"benchmark": entry["dataset"], "method": entry["method"],
                         "n": entry["n"], "n_pos": entry["n_pos"],
                         "auroc": entry["auroc"], "auprc": entry["auprc"]})

    for path in sorted(args.results.glob("splice_*.json")):
        if "smoke" in path.name:
            continue
        entry = json.loads(path.read_text())
        model = Path(entry.get("model", path.stem)).parent.name.removeprefix("axial-")
        rows.append({"benchmark": "splice_canonical_vs_random", "method": f"axial-{model}",
                     "n": entry["donor"]["n"] + entry["acceptor"]["n"], "n_pos": np.nan,
                     "auroc": round(entry["auc_canonical_vs_random"], 4), "auprc": np.nan})

    frame = pd.DataFrame(rows)
    csv = args.results / "summary.csv"
    frame.to_csv(csv, index=False)

    lines = ["# Benchmark summary", ""]
    for benchmark, group in frame.groupby("benchmark", sort=True):
        group = group.sort_values("auroc", ascending=False)
        lines += [f"## {benchmark}", "",
                  "| method | n | n_pos | AUROC | AUPRC |",
                  "|---|---:|---:|---:|---:|"]
        for _, r in group.iterrows():
            n_pos = "" if pd.isna(r["n_pos"]) else f"{int(r['n_pos'])}"
            auprc = "" if pd.isna(r["auprc"]) else f"{r['auprc']:.4f}"
            lines.append(f"| {r['method']} | {int(r['n'])} | {n_pos} | {r['auroc']:.4f} | {auprc} |")
        lines.append("")
    md = args.results / "SUMMARY.md"
    md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {csv} and {md}")


if __name__ == "__main__":
    main()

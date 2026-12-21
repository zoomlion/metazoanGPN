"""Normalise the downloaded benchmark tables into one schema.

Output per dataset: ``benchmark/data/curated/<dataset>/variants.parquet`` with

    dataset, chrom, pos, ref, alt, y, consequence

plus an index CSV summarising rows / positives / consequence classes.

Example
-------
    python benchmark/scripts/curate_benchmarks.py \
      --raw benchmark/data/raw/songlab --out benchmark/data/curated
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

DATASETS = [
    "clinvar_vs_benign",
    "cosmic",
    "omim_traitgym",
    "ukb_finemapped_coding",
    "ukb_finemapped_nc_traitgym",
    "gnomad_balanced",
]


def normalise(path: Path, dataset: str) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    label_col = "label" if "label" in frame.columns else ("y" if "y" in frame.columns else None)
    if label_col is None:
        raise SystemExit(f"{dataset}: no label column")
    y = frame[label_col]
    if y.dtype == bool:
        y = y.astype(int)
    else:
        y = y.map({"Pathogenic": 1, "Benign": 0, "pathogenic": 1, "benign": 0}).fillna(y).astype(int)
    out = pd.DataFrame({
        "dataset": dataset,
        "chrom": frame["chrom"].astype(str),
        "pos": frame["pos"].astype("int64"),
        "ref": frame["ref"].astype(str).str.upper(),
        "alt": frame["alt"].astype(str).str.upper(),
        "y": y.astype("int8"),
    })
    if "consequence" in frame.columns:
        out["consequence"] = frame["consequence"].astype(str)
    else:
        out["consequence"] = ""
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for dataset in DATASETS:
        path = args.raw / dataset / "test.parquet"
        if not path.exists():
            print(f"skip {dataset}: missing")
            continue
        frame = normalise(path, dataset)
        out_dir = args.out / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out_dir / "variants.parquet", index=False)
        top = frame["consequence"].value_counts().head(3).to_dict() if "consequence" in frame else {}
        rows.append({
            "dataset": dataset,
            "n": int(len(frame)),
            "n_pos": int(frame["y"].sum()),
            "pos_rate": round(float(frame["y"].mean()), 4),
            "top_consequences": top,
        })
        print(f"{dataset:34s} n={len(frame):9d} pos={int(frame['y'].sum()):8d} "
              f"rate={frame['y'].mean():.3f}", flush=True)

    index = pd.DataFrame([{k: v for k, v in r.items() if k != "top_consequences"} for r in rows])
    index.to_csv(args.out / "index.csv", index=False)
    (args.out / "index.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(index.to_string(index=False))


if __name__ == "__main__":
    main()

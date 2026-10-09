"""Filter each benchmark variant set to CNE-covered, ref-matched positions.

Outputs (namespaced by the clade selected via GPN_CLADE):
  data/interim/<clade>/variants_in_cne/<name>.parquet  chrom,pos0,pos,ref,alt,y,label_raw,split,row_id
  data/processed/<clade>/vep_inputs/<name>.parquet     chrom,pos,ref,alt   (CLI input, 1-based)

`row_id` is the original row index in the raw predictions parquet, so official
score files (one `score` column aligned by row) can be joined later.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

BENCH = Path(__file__).resolve().parents[1]
CLADE = os.environ.get("GPN_CLADE", "Gnathostomata")
RAW = BENCH / "data/raw/songlab"
INTERIM = BENCH / "data/interim" / CLADE
VEP_IN = BENCH / "data/processed" / CLADE / "vep_inputs"

DATASETS: dict[str, dict] = {
    "gnomad_balanced": {"path": RAW / "gnomad_balanced/test.parquet"},
    "omim_traitgym": {"path": RAW / "omim_traitgym/test.parquet"},
    "ukb_finemapped_nc_traitgym": {"path": RAW / "ukb_finemapped_nc_traitgym/test.parquet"},
    "clinvar_vs_benign": {
        "path": RAW / "clinvar_vs_benign/test.parquet",
        "positive": {"pathogenic", "pathogenic/likely_pathogenic", "likely_pathogenic"},
    },
    "cosmic": {"path": RAW / "cosmic/test.parquet"},
    "ukb_finemapped_coding": {"path": RAW / "ukb_finemapped_coding/test.parquet"},
}


def normalize_label(series: pd.Series, positive: set[str] | None) -> pd.Series:
    if series.dtype == bool:
        return series.astype(int)
    if positive is not None:
        return series.astype(str).str.lower().isin(positive).astype(int)
    if set(series.unique()) <= {0, 1}:
        return series.astype(int)
    raise ValueError(f"cannot normalize labels: {series.unique()[:5]}")


def main() -> None:
    (INTERIM / "variants_in_cne").mkdir(parents=True, exist_ok=True)
    VEP_IN.mkdir(parents=True, exist_ok=True)

    positions = pd.read_parquet(INTERIM / "cne_positions.parquet")
    positions = positions.rename(columns={"ref": "cne_ref"})[["chrom", "pos0", "cne_ref", "split"]]
    positions["chrom"] = positions["chrom"].astype(str)
    positions["cne_ref"] = positions["cne_ref"].astype(str)
    by_chrom = {c: g for c, g in positions.groupby("chrom", observed=True)}

    for name, spec in DATASETS.items():
        frame = pd.read_parquet(spec["path"]).reset_index(names="row_id")
        frame["chrom"] = "chr" + frame["chrom"].astype(str)
        frame["pos"] = frame["pos"].astype("int64")
        frame["pos0"] = frame["pos"] - 1
        frame["ref"] = frame["ref"].astype(str).str.upper()
        frame["alt"] = frame["alt"].astype(str).str.upper()
        pieces = [
            sub.merge(by_chrom[chrom], on=["chrom", "pos0"], how="inner")
            for chrom, sub in frame.groupby("chrom")
            if chrom in by_chrom
        ]
        merged = pd.concat(pieces, ignore_index=True) if pieces else frame.iloc[:0]
        merged = merged[merged["ref"] == merged["cne_ref"]].copy()
        merged["y"] = normalize_label(merged["label"], spec.get("positive"))
        merged["label_raw"] = merged["label"].astype(str)
        out = merged[["chrom", "pos0", "pos", "ref", "alt", "y", "label_raw", "split", "row_id"]]
        out.to_parquet(INTERIM / "variants_in_cne" / f"{name}.parquet", index=False)
        out[["chrom", "pos", "ref", "alt"]].to_parquet(VEP_IN / f"{name}.parquet", index=False)
        held = out[out["split"] == "validation"]
        print(
            f"{name:28s} in-CNE {len(out):>6,} | y=1 {int(out.y.sum()):>6,} | held-out {len(held):>4,}"
            f" | held-out y=1 {int(held.y.sum()):>4,}"
        )


if __name__ == "__main__":
    main()

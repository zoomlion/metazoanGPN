"""Export CNE coverage from the prepared zarr: element intervals and per-position ref bases.

Reproduces the element-level train/validation split used by build_windows.py
(same RNG, same seed, same iteration order) so downstream benchmarks can report
held-out-only metrics.

Outputs (benchmark/data/interim/<clade>/, clade via GPN_CLADE):
  cne_intervals.parquet  chrom, start, end, split
  cne_positions.parquet  chrom, pos0, ref, split, valid   (one row per stored reference base)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

BENCH = Path(__file__).resolve().parents[1]
ROOT = BENCH.parent
sys.path.insert(0, str(ROOT / "src"))
from metazoangpn.data.common import N_SPECIES, iter_usable_elements  # noqa: E402
from metazoangpn.config.paths import data_root  # noqa: E402

CLADE = os.environ.get("GPN_CLADE", "Gnathostomata")
DATA_ROOT = data_root()
ZIP = DATA_ROOT / "raw" / CLADE / f"{CLADE}_element_cne.fas.zip"
STORE = DATA_ROOT / "prepared-msa" / CLADE / f"{N_SPECIES}.zarr"
OUT = BENCH / "data/interim" / CLADE
WINDOW = 128
VAL_FRAC = 0.05
SEED = 42


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    store = zarr.open(str(STORE), mode="r")
    rng = np.random.default_rng(SEED)

    intervals: list[tuple[str, int, int, str]] = []
    chunks: list[pd.DataFrame] = []
    for element in iter_usable_elements(str(ZIP)):
        if element.span < WINDOW:
            continue
        split = "validation" if rng.random() < VAL_FRAC else "train"
        intervals.append((element.chrom, element.start0, element.start0 + element.span, split))
        ref = np.asarray(store[element.chrom][element.start0 : element.start0 + element.span, 0])
        ref = ref.reshape(-1).view("S1")
        chunks.append(
            pd.DataFrame(
                {
                    "chrom": pd.Categorical([element.chrom] * element.span, categories=[f"chr{i}" for i in range(1, 23)] + ["chrX"]),
                    "pos0": np.arange(element.start0, element.start0 + element.span, dtype=np.int32),
                    "ref": pd.Categorical(np.char.decode(ref)),
                    "split": pd.Categorical([split] * element.span, categories=["train", "validation"]),
                }
            )
        )

    positions = pd.concat(chunks, ignore_index=True)
    positions["valid"] = positions["ref"].isin(list("ACGT"))
    intervals_frame = pd.DataFrame(intervals, columns=["chrom", "start", "end", "split"])

    intervals_frame.to_parquet(OUT / "cne_intervals.parquet", index=False)
    positions.to_parquet(OUT / "cne_positions.parquet", index=False)

    summary = {
        "elements": int(len(intervals_frame)),
        "elements_train": int((intervals_frame.split == "train").sum()),
        "elements_validation": int((intervals_frame.split == "validation").sum()),
        "positions": int(len(positions)),
        "positions_valid_acgt": int(positions.valid.sum()),
        "positions_validation": int((positions.split == "validation").sum()),
        "positions_valid_validation": int(((positions.split == "validation") & positions.valid).sum()),
        "per_chrom_positions": positions.groupby("chrom", observed=True).size().to_dict(),
    }
    print(summary)


if __name__ == "__main__":
    main()

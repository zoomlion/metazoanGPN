"""Agreement between our CNE model and the official GPN-Star V100 scores.

Reports Spearman/Pearson correlation on the same in-CNE variants (all and
held-out).
"""

from __future__ import annotations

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


def main() -> None:
    report = {}
    for path in sorted(INTERIM.glob("*.parquet")):
        name = path.stem
        official_path = RAW / name / "predictions/GPN-Star-V100.parquet"
        if not official_path.exists():
            continue
        frame = pd.read_parquet(path).reset_index(drop=True)
        ours = pd.read_parquet(SCORES / f"{name}__ours.parquet")["score"].to_numpy()
        official = pd.read_parquet(official_path)["score"].to_numpy()[frame["row_id"].to_numpy()]
        entry = {}
        for subset_name, subset in (("held_out", frame[frame.split == "validation"]), ("all_cne", frame)):
            if len(subset) < 10:
                entry[subset_name] = {"n": int(len(subset)), "note": "too few"}
                continue
            index = subset.index.to_numpy()
            a = ours[index]
            b = official[index]
            spearman = float(
                np.corrcoef(pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy())[0, 1]
            )
            entry[subset_name] = {
                "n": int(len(index)),
                "spearman": round(spearman, 4),
                "pearson": round(float(np.corrcoef(a, b)[0, 1]), 4),
            }
        report[name] = entry
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "compare_official.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

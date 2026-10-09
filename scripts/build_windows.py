"""Build the GPN-Star interval dataset from usable CNE elements.

Sampling follows the upstream GPN-MSA/GPN-Star convention: 128 bp windows with
64 bp stride, each emitted once on the ``+`` strand and once reverse-complemented
(``-``). ``lowercase`` is the real soft-masking of the reference row, oriented to
each window's strand. ``phyloP``/``phastCons`` are constants (conservation
reweighting disabled for the first model). Splits are assigned per element.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import iter_usable_elements  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    parser.add_argument("out_dir", type=Path, help="e.g. prepared-dataset")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--step", type=int, default=64)
    parser.add_argument("--validation-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="delete existing dataset")
    args = parser.parse_args()

    if args.out_dir.exists():
        if not args.force:
            raise SystemExit(f"{args.out_dir} exists; pass --force to rebuild")
        shutil.rmtree(args.out_dir)

    window, step = args.window, args.step
    rng = np.random.default_rng(args.seed)
    rows: dict[str, list[tuple[str, int, int, str, np.ndarray]]] = {
        "train": [],
        "validation": [],
    }
    elements: dict[str, int] = {"train": 0, "validation": 0}
    lowercase_bases = 0
    total_bases = 0

    for element in iter_usable_elements(str(args.zip_path)):
        if element.span < window:
            continue
        split = "validation" if rng.random() < args.validation_frac else "train"
        elements[split] += 1
        human = np.frombuffer(element.human_seq.encode("ascii"), dtype="S1")[
            element.cols
        ]
        case = np.char.islower(human)
        for offset in range(0, element.span - window + 1, step):
            start0 = element.start0 + offset
            lower = case[offset : offset + window]
            rows[split].append((element.chrom, start0, start0 + window, "+", lower))
            rows[split].append(
                (element.chrom, start0, start0 + window, "-", lower[::-1])
            )
            lowercase_bases += int(lower.sum()) * 2
            total_bases += window * 2

    dataset = {}
    stats: dict[str, object] = {
        "window": window,
        "step": step,
        "validation_frac": args.validation_frac,
        "seed": args.seed,
        "splits": {},
    }
    for split, split_rows in rows.items():
        count = len(split_rows)
        data = {
            "chrom": [row[0] for row in split_rows],
            "start": np.array([row[1] for row in split_rows], dtype=np.int64),
            "end": np.array([row[2] for row in split_rows], dtype=np.int64),
            "strand": [row[3] for row in split_rows],
            "lowercase": (
                np.stack([row[4] for row in split_rows]).astype(bool)
                if count
                else np.zeros((0, window), dtype=bool)
            ),
            "phyloP": np.zeros((count, window), dtype=np.float32),
            "phastCons": np.zeros((count, window), dtype=np.float32),
        }
        dataset[split] = Dataset.from_dict(data)
        stats["splits"][split] = {"elements": elements[split], "windows": count}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, split_dataset in dataset.items():
        split_dataset.to_parquet(str(args.out_dir / f"{split}.parquet"))
    stats["lowercase_base_fraction"] = (
        lowercase_bases / total_bases if total_bases else 0.0
    )
    stats_path = args.out_dir.parent / f"{args.out_dir.name}_build_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

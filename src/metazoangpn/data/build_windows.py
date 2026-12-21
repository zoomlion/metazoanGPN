"""Build the GPN-Star interval dataset from element-level alignment windows.

Windows are 128 bp with 64 bp stride, emitted once per strand.  In ``packed``
layout coordinates come from the deterministic element-space packer (same one
``cne_to_zarr.py`` uses); in ``alignment`` layout they come from the ``ref``
skeleton.  ``lowercase`` is taken from the frame row's soft-masking case and
oriented to each window's strand; ``phyloP``/``phastCons`` stay constant for the
first model.  Splits are assigned per element.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from metazoangpn.data.common import (  # noqa: E402
    Packer,
    chrom_from_accession,
    iter_alignment_elements,
    orient_sequence,
)
from metazoangpn.data.specs import CladeSpec, resolve_spec  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("element_path", type=Path)
    parser.add_argument("out_dir", type=Path, help="e.g. prepared-dataset/<clade>")
    parser.add_argument("--clade", help="clade name (uses its CladeSpec)")
    parser.add_argument("--spec", type=Path, help="explicit CladeSpec JSON")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--step", type=int, default=64)
    parser.add_argument("--validation-frac", type=float, default=0.05)
    parser.add_argument("--holdout-chroms", default=None,
                        help="comma-separated query-species chromosomes used as validation")
    parser.add_argument("--split-species", default="Homo_sapiens",
                        help="species whose chromosome defines the holdout split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="delete existing dataset")
    args = parser.parse_args()

    if not args.clade and not args.spec:
        raise SystemExit("pass --clade or --spec")
    spec: CladeSpec = resolve_spec(args.clade or "", args.spec)
    layout = spec.layout
    if layout not in {"alignment", "packed"}:
        raise SystemExit(f"unsupported layout: {layout!r}")

    if args.out_dir.exists():
        if not args.force:
            raise SystemExit(f"{args.out_dir} exists; pass --force to rebuild")
        shutil.rmtree(args.out_dir)

    window, step = args.window, args.step
    holdout = (
        {c.strip() for c in args.holdout_chroms.split(",") if c.strip()}
        if args.holdout_chroms else None
    )
    rng = np.random.default_rng(args.seed)
    rows: dict[str, list[tuple[str, int, int, str, np.ndarray]]] = {
        "train": [],
        "validation": [],
    }
    elements = {"train": 0, "validation": 0}
    lowercase_bases = 0
    total_bases = 0
    packer = Packer(spec.pseudo_chrom_len)

    for element in iter_alignment_elements(str(args.element_path), spec, args.limit):
        if layout == "packed":
            chrom, start0 = packer.put(element.span)
        else:
            if not element.has_ref:
                raise SystemExit(
                    "alignment layout needs a ref skeleton; "
                    "extended alignments must use layout=packed"
                )
            chrom, start0 = element.chrom, element.start0

        if element.span < window:
            continue
        if holdout is not None:
            chrom_name = None
            for row in element.rows:
                if row[0] == args.split_species:
                    chrom_name = chrom_from_accession(row[1]) or row[1]
                    break
            split = "validation" if chrom_name in holdout else "train"
        else:
            split = "validation" if rng.random() < args.validation_frac else "train"
        elements[split] += 1
        flip = element.has_ref and element.strand == "-"
        frame = orient_sequence(element.frame_seq, "-" if flip else "+")
        case = np.char.islower(np.frombuffer(frame.encode("ascii"), dtype="S1"))
        for offset in range(0, element.span - window + 1, step):
            start = start0 + offset
            lower = case[offset : offset + window]
            rows[split].append((chrom, start, start + window, "+", lower))
            rows[split].append((chrom, start, start + window, "-", lower[::-1]))
            lowercase_bases += int(lower.sum()) * 2
            total_bases += window * 2

    stats: dict[str, object] = {
        "window": window,
        "step": step,
        "validation_frac": args.validation_frac,
        "seed": args.seed,
        "layout": layout,
        "anchor": spec.anchor,
        "splits": {},
    }
    def write_split(split: str, split_rows: list, path: Path) -> int:
        count = len(split_rows)
        lowercase = (
            np.stack([row[4] for row in split_rows]).astype(bool)
            if count
            else np.zeros((0, window), dtype=bool)
        )
        table = pa.table(
            {
                "chrom": pa.array([row[0] for row in split_rows], type=pa.string()),
                "start": pa.array([row[1] for row in split_rows], type=pa.int64()),
                "end": pa.array([row[2] for row in split_rows], type=pa.int64()),
                "strand": pa.array([row[3] for row in split_rows], type=pa.string()),
                "lowercase": pa.FixedSizeListArray.from_arrays(
                    pa.array(lowercase.reshape(-1), type=pa.bool_()), window
                ) if count else pa.array([], type=pa.list_(pa.bool_())),
                "phyloP": pa.FixedSizeListArray.from_arrays(
                    pa.array(np.zeros(count * window, dtype=np.float32)), window
                ) if count else pa.array([], type=pa.list_(pa.float32())),
                "phastCons": pa.FixedSizeListArray.from_arrays(
                    pa.array(np.zeros(count * window, dtype=np.float32)), window
                ) if count else pa.array([], type=pa.list_(pa.float32())),
            }
        )
        pq.write_table(table, str(path), compression="zstd")
        stats["splits"][split] = {"elements": elements[split], "windows": count}
        return count

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, split_rows in rows.items():
        write_split(split, split_rows, args.out_dir / f"{split}.parquet")
    stats["lowercase_base_fraction"] = (
        lowercase_bases / total_bases if total_bases else 0.0
    )
    stats_path = args.out_dir.parent / f"{args.out_dir.name}_build_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

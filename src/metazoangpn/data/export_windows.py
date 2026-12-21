"""Export prepared windows to a plain memmap store (no zarr at training time).

Produces, per split::

    windows_<split>.npy   # (n_windows, 128, N) uint8 token ids
    meta_<split>.parquet  # chrom/start/end/strand/lowercase/phyloP/phastCons

Rows are read in pseudo-chromosome order and each array is loaded once, so the
export is sequential instead of millions of random zarr reads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset

from gpn.data import ReverseComplementer  # noqa: E402
from gpn.star.data import GenomeMSA  # noqa: E402
from gpn.star.utils import find_directory_sum_paths  # noqa: E402
from metazoangpn.data.specs import CladeSpec, resolve_spec  # noqa: E402

META_COLUMNS = [
    "chrom",
    "start",
    "end",
    "strand",
    "lowercase",
    "phyloP",
    "phastCons",
]


def export_split(
    meta: pd.DataFrame,
    msa: GenomeMSA,
    out_prefix: Path,
    batch: int = 8192,
) -> dict:
    total = len(meta)
    window = int((meta["end"] - meta["start"]).iloc[0])
    n_species = msa.n_species
    array = np.lib.format.open_memmap(
        out_prefix.with_suffix(".npy"),
        mode="w+",
        dtype=np.uint8,
        shape=(total, window, n_species),
    )
    revcomp = ReverseComplementer()
    chroms = meta["chrom"].astype(str).to_numpy()
    starts = meta["start"].to_numpy()
    ends = meta["end"].to_numpy()
    strands = meta["strand"].astype(str).to_numpy()

    run_start = 0
    while run_start < total:
        run_stop = run_start
        while run_stop < total and chroms[run_stop] == chroms[run_start]:
            run_stop += 1
        array_c = np.asarray(msa.data[chroms[run_start]][:])
        view = np.lib.stride_tricks.sliding_window_view(array_c, window, axis=0)
        for start_index in range(run_start, run_stop, batch):
            stop_index = min(run_stop, start_index + batch)
            windows = view[starts[start_index:stop_index]]
            windows = np.transpose(windows, (0, 2, 1))
            flip = strands[start_index:stop_index] == "-"
            if flip.any():
                windows[flip] = revcomp(windows[flip], position_axis=1)
            array[start_index:stop_index] = msa.tokenizer(windows)
            print(f"  {stop_index}/{total}", flush=True)
        run_start = run_stop
    array.flush()
    Dataset.from_dict({column: meta[column].to_numpy() for column in META_COLUMNS}).to_parquet(
        str(out_prefix.with_name(out_prefix.name + "_meta.parquet"))
    )
    return {"windows": total, "window": window, "n_species": n_species}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clade", required=True)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--msa-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8192)
    args = parser.parse_args()

    spec: CladeSpec = resolve_spec(args.clade, args.spec)
    paths = find_directory_sum_paths(args.msa_root)
    n_species = spec.n_species
    if n_species not in paths:
        raise SystemExit(f"MSA store for {n_species} species not found in {args.msa_root}")
    msa = GenomeMSA(paths[n_species], n_species=n_species, in_memory=False)

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"clade": args.clade, "splits": {}}
    for split in ("train", "validation"):
        path = args.dataset / f"{split}.parquet"
        if not path.is_file():
            continue
        meta = pd.read_parquet(path)
        summary["splits"][split] = export_split(
            meta, msa, args.out / split, batch=args.batch
        )
    (args.out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

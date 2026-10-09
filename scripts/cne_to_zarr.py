"""Convert the Gnathostomata element CNE alignments into a GPN-Star Zarr store.

Output layout::

    prepared-msa/Gnathostomata/20.zarr/          # zarr v2, one array per chromosome
    prepared-msa/Gnathostomata/20/all.zarr -> ../20.zarr
    prepared-msa/Gnathostomata/20/species.txt
    prepared-msa/Gnathostomata/20/stats.json

The reference species (Homo_sapiens, GRCh38) is column 0. Alignment columns
where the reference has a gap (insertions relative to the reference) are
dropped, matching the upstream GPN-MSA/GPN-Star construction. Non-ACGT symbols
are stored as ``-``. Placeholder ``ref`` rows are discarded.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CHROM_SIZES,
    N_SPECIES,
    SPECIES,
    SPECIES_INDEX,
    iter_usable_elements,
    reference_frame_nucleotides,
)

CHUNK = (512, N_SPECIES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    parser.add_argument("out_store", type=Path, help="e.g. prepared-msa/Gnathostomata/20.zarr")
    parser.add_argument("--limit", type=int, default=None, help="only first N elements")
    parser.add_argument("--force", action="store_true", help="delete existing store")
    args = parser.parse_args()

    if args.out_store.exists():
        if not args.force:
            raise SystemExit(f"{args.out_store} exists; pass --force to rebuild")
        shutil.rmtree(args.out_store)
    args.out_store.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, zarr.Array] = {}

    def array_for(chrom: str) -> zarr.Array:
        if chrom not in arrays:
            arrays[chrom] = zarr.create_array(
                store=str(args.out_store),
                name=chrom,
                shape=(CHROM_SIZES[chrom], N_SPECIES),
                dtype="S1",
                chunks=CHUNK,
                fill_value=b"-",
                zarr_format=2,
            )
        return arrays[chrom]

    for element in iter_usable_elements(str(args.zip_path), args.limit):
        block = np.full((element.span, N_SPECIES), b"-", dtype="S1")
        for species, _, _, _, _, seq in element.parsed:
            block[:, SPECIES_INDEX[species]] = reference_frame_nucleotides(
                seq, element.cols, element.strand
            )
        array = array_for(element.chrom)
        array[element.start0 : element.start0 + element.span] = block

    stats = iter_usable_elements.stats  # type: ignore[attr-defined]
    (args.out_store.parent / "species.txt").write_text("\n".join(SPECIES) + "\n")
    (args.out_store.parent / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

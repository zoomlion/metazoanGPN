"""Build a reference-free GPN-Star zarr store from an element-level CNE alignment.

Two layouts are supported (``spec.layout``):

- ``alignment``: blocks sit at their ``ref`` skeleton coordinates (the skeleton
  row is the frame and is pruned from training data);
- ``packed``: blocks are written sequentially into pseudo chromosomes.  Required
  for extended alignments, whose column count no longer equals a genomic span.

Either way the synthetic ``ref`` row never becomes training data, and missing
species are stored as all-gap columns.  Column 0 is ``spec.anchor``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import zarr

from metazoangpn.data.common import (  # noqa: E402
    Packer,
    iter_alignment_elements,
    orient_sequence,
)
from metazoangpn.data.specs import CladeSpec, resolve_spec  # noqa: E402

CHUNK_ROWS = 512
MIN_ROWS = 1 << 20
_ACGT = frozenset("ACGT")


def encode(seq: str) -> np.ndarray:
    """Uppercase and map anything outside A/C/G/T to a gap."""

    upper = seq.upper()
    cleaned = "".join(char if char in _ACGT else "-" for char in upper)
    return np.frombuffer(cleaned.encode("ascii"), dtype="S1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("element_path", type=Path)
    parser.add_argument("out_store", type=Path, help="e.g. prepared-msa/<clade>/<N>.zarr")
    parser.add_argument("--clade", help="clade name (uses its CladeSpec)")
    parser.add_argument("--spec", type=Path, help="explicit CladeSpec JSON")
    parser.add_argument("--limit", type=int, default=None, help="only first N blocks")
    parser.add_argument("--force", action="store_true", help="delete existing store")
    args = parser.parse_args()

    if not args.clade and not args.spec:
        raise SystemExit("pass --clade or --spec")
    spec: CladeSpec = resolve_spec(args.clade or "", args.spec)
    index = spec.index()
    n_species = spec.n_species
    layout = spec.layout
    if layout not in {"alignment", "packed"}:
        raise SystemExit(f"unsupported layout: {layout!r}")

    if args.out_store.exists():
        if not args.force:
            raise SystemExit(f"{args.out_store} exists; pass --force to rebuild")
        shutil.rmtree(args.out_store)
    args.out_store.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, zarr.Array] = {}
    packer = Packer(spec.pseudo_chrom_len)
    element_rows: list[tuple[str, str, int, int, int, bool]] = []

    def array_for(chrom: str, needed_rows: int) -> zarr.Array:
        array = arrays.get(chrom)
        if array is None:
            size = max(MIN_ROWS, -(-needed_rows // CHUNK_ROWS) * CHUNK_ROWS)
            array = zarr.create_array(
                store=str(args.out_store),
                name=chrom,
                shape=(size, n_species),
                chunks=(CHUNK_ROWS, n_species),
                dtype="S1",
                fill_value=b"-",
                zarr_format=2,
            )
            arrays[chrom] = array
        elif array.shape[0] < needed_rows:
            size = -(-needed_rows // CHUNK_ROWS) * CHUNK_ROWS
            array.resize((size, n_species))
        return array

    for element_index, element in enumerate(
        iter_alignment_elements(str(args.element_path), spec, args.limit)
    ):
        if layout == "packed":
            chrom, start0 = packer.put(element.span)
        else:
            if not element.has_ref:
                raise SystemExit(
                    "alignment layout needs a ref skeleton; "
                    "extended alignments must use layout=packed"
                )
            chrom, start0 = element.chrom, element.start0

        block = np.full((element.span, n_species), b"-", dtype="S1")
        flip = element.has_ref and element.strand == "-"
        for species, _, _, _, _, seq in element.rows:
            position = index.get(species)
            if position is None:
                continue
            oriented = orient_sequence(seq, "-" if flip else "+")
            block[:, position] = encode(oriented)
        array = array_for(chrom, start0 + element.span)
        array[start0 : start0 + element.span] = block
        element_rows.append(
            (
                f"E{element_index:07d}",
                chrom,
                start0,
                element.span,
                element.n_rows,
                element.has_ref,
            )
        )

    stats = iter_alignment_elements.stats  # type: ignore[attr-defined]
    stats["layout"] = layout
    stats["anchor"] = spec.anchor
    (args.out_store.parent / "species.txt").write_text(
        "\n".join(spec.species) + "\n"
    )
    (args.out_store.parent / "stats.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    with (args.out_store.parent / "elements.tsv").open("w", encoding="utf-8") as out:
        out.write("element_id\tchrom\tstart\tspan\tn_rows\thas_ref\n")
        for row in element_rows:
            out.write("\t".join(str(value) for value in row) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

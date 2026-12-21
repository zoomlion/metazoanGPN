"""Detect a reference-free CladeSpec from an element-level CNE alignment.

The alignment's ``ref`` row is the ungapped skeleton that defines the frame; it
is *not* training data.  This script samples blocks to recover:

- the real species present in the clade (the ``ref`` row is pruned),
- an anchor species (column 0: present in the most blocks, fewest gaps),
- the ref scaffolds that will become zarr array names.

Writes ``configs/specs/<clade>.json`` (see ``scripts/specs.py``).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from metazoangpn.config import paths
from metazoangpn.data.common import iter_blocks, iter_headers  # noqa: E402
from metazoangpn.data.specs import REF_LABEL, CladeSpec, spec_path  # noqa: E402


def detect(
    element_path: Path, clade: str, max_blocks: int, anchor: str | None = None
) -> CladeSpec:
    presence: dict[str, int] = {}
    gaps: dict[str, int] = {}
    columns: dict[str, int] = {}
    all_species = sorted(
        {
            header.split(".", 1)[0]
            for header in iter_headers(str(element_path))
            if header.split(".", 1)[0] != REF_LABEL
        }
    )
    scaffolds: set[str] = set()
    blocks = 0
    ref_blocks = 0

    for rows in iter_blocks(str(element_path)):
        if blocks >= max_blocks:
            break
        ref_row = None
        species_rows = []
        for header, seq in rows:
            species = header.split(".", 1)[0]
            if species == REF_LABEL:
                ref_row = (header, seq)
            else:
                species_rows.append((species, seq))
        if ref_row is not None:
            ref_blocks += 1
            ref_header = ref_row[0]
            accession = ref_header.split(".", 1)[1].rsplit(":", 1)[0][:-1]
            if accession:
                scaffolds.add(accession)
            span = len(ref_row[1])
        else:
            if not species_rows:
                continue
            span = len(species_rows[0][1])
        if not species_rows:
            continue
        if any(len(seq) != span for _, seq in species_rows):
            continue
        blocks += 1
        for species, seq in species_rows:
            presence[species] = presence.get(species, 0) + 1
            gaps[species] = gaps.get(species, 0) + seq.count("-")
            columns[species] = columns.get(species, 0) + span

    if not blocks:
        raise SystemExit(f"No usable blocks with a {REF_LABEL!r} skeleton in {element_path}")

    for name in all_species:
        presence.setdefault(name, 0)
        gaps.setdefault(name, 0)
        columns.setdefault(name, 0)
    species = sorted(presence)
    if anchor is not None:
        if anchor not in presence:
            raise SystemExit(f"anchor {anchor!r} not present in the sampled blocks")
    else:
        anchor = min(
            species,
            key=lambda name: (
                -presence[name],
                gaps[name] / max(columns[name], 1),
                name,
            ),
        )

    ordered = [anchor] + [name for name in species if name != anchor]
    stats = {
        "source": str(element_path),
        "blocks_scanned": blocks,
        "blocks_with_ref": ref_blocks,
        "scaffolds_seen": len(scaffolds),
        "species_detected": len(ordered),
        "species_total": len(all_species),
        "anchor": anchor,
        "anchor_block_coverage": presence[anchor] / blocks,
        "anchor_gap_fraction": gaps[anchor] / max(columns[anchor], 1),
        "min_species_block_coverage": min(presence.values()) / blocks,
        "species_block_coverage": {
            name: presence[name] / blocks for name in ordered
        },
    }
    return CladeSpec(
        name=clade,
        species=ordered,
        anchor=anchor,
        layout="packed" if ref_blocks == 0 else "alignment",
        clade_thres=0.2,
        tree_source="timetree",
        rate=0.002,
        timestamp=date.today().isoformat(),
        stats=stats,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clade")
    parser.add_argument("--path", type=Path, help="element FASTA (default: manifest)")
    parser.add_argument(
        "--blocks",
        type=int,
        default=3000,
        help="number of blocks to sample (default: 3000)",
    )
    parser.add_argument("--anchor", help="force a specific anchor species")
    parser.add_argument("--out", type=Path, help="default: configs/specs/<clade>.json")
    parser.add_argument("--force", action="store_true", help="overwrite existing spec")
    args = parser.parse_args()

    out = args.out or spec_path(args.clade)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; pass --force to overwrite")

    element_path = args.path
    if element_path is None:
        try:
            element_path = paths.clade_path(args.clade, "element_fas")
        except (FileNotFoundError, KeyError, ValueError):
            element_path = paths.data_root() / "raw" / args.clade / "element_cne.fas"
    if not element_path.is_file():
        raise SystemExit(f"element alignment not found: {element_path}")

    spec = detect(element_path, args.clade, args.blocks, args.anchor)
    spec.save(out)
    print(json.dumps(spec.stats, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

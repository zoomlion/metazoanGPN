"""Remap element alignments onto one target species' genome coordinates.

Drops columns where the target species has a gap and orients every block to the
target species' plus strand, so variant positions map to contiguous columns.
The synthetic ``ref`` row is discarded and the target species becomes column 0.

Outputs (text only, no zarr)::

    <out_dir>/element_cne_genome.fas
    <out_dir>/elements.tsv         element_id, offset, nbytes, chrom, start0, span, n_species
    <out_dir>/species.txt

Usage::

    scripts/remap_to_genome.py in.fas out_dir --species Homo_sapiens --clade Gnathostomata_ext64
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from metazoangpn.data.common import COMPLEMENT_TABLE, iter_blocks, parse_header  # noqa: E402
from metazoangpn.data.specs import REF_LABEL, resolve_spec  # noqa: E402

_ACGT = frozenset("ACGTacgt")


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT_TABLE)[::-1]


def chrom_from_accession(accession: str) -> str:
    base = accession.split(".")[0]
    if base.startswith("NC_"):
        try:
            number = int(base[3:])
        except ValueError:
            return accession
        if 1 <= number <= 22:
            return f"chr{number}"
        if number == 23:
            return "chrX"
        if number == 24:
            return "chrY"
    return accession


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("element_path", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--clade", required=True)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--species", default="Homo_sapiens")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    spec = resolve_spec(args.clade, args.spec)
    if args.species not in spec.species:
        raise SystemExit(f"{args.species} not in the CladeSpec species list")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fas_path = args.out_dir / "element_cne_genome.fas"
    index_path = args.out_dir / "elements.tsv"
    if fas_path.exists() and not args.force:
        raise SystemExit(f"{fas_path} exists; pass --force")

    stats = {
        "blocks_total": 0,
        "blocks_written": 0,
        "skipped_no_target": 0,
        "skipped_malformed": 0,
        "bases_written": 0,
        "species": args.species,
    }

    with fas_path.open("w", encoding="utf-8") as out, index_path.open(
        "w", encoding="utf-8"
    ) as index:
        index.write("element_id\toffset\tnbytes\tchrom\tstart0\tspan\tn_species\n")
        for rows in iter_blocks(str(args.element_path)):
            stats["blocks_total"] += 1
            target = None
            parsed = []
            seen: set[str] = set()
            for header, seq in rows:
                species = header.split(".", 1)[0]
                if species == REF_LABEL:
                    continue
                if species not in spec.species or species in seen:
                    continue
                seen.add(species)
                try:
                    _, accession, strand, start, end = parse_header(header)
                except (ValueError, IndexError):
                    continue
                if species == args.species:
                    target = (accession, strand, start, end, seq)
                parsed.append((species, seq))
            if target is None or not parsed:
                stats["skipped_no_target"] += 1
                continue
            accession, strand, start, end, target_seq = target
            lengths = {len(seq) for _, seq in parsed}
            if len(lengths) != 1:
                stats["skipped_malformed"] += 1
                continue
            if len(target_seq.replace("-", "")) != end - start + 1:
                stats["skipped_malformed"] += 1
                continue

            if strand == "-":
                oriented = [(species, revcomp(seq)) for species, seq in parsed]
            else:
                oriented = list(parsed)
            target_oriented = next(seq for species, seq in oriented if species == args.species)
            keep = [i for i, char in enumerate(target_oriented) if char != "-"]
            span = len(keep)
            start0 = start - 1
            chrom = chrom_from_accession(accession)

            block_rows = []
            for species, seq in oriented:
                block_rows.append((species, "".join(seq[i] for i in keep)))
            # target species first
            block_rows.sort(key=lambda item: 0 if item[0] == args.species else 1)

            payload = ["###\n"]
            payload.extend(f">{species}\n{seq}\n" for species, seq in block_rows)
            text = "".join(payload)
            offset = out.tell()
            out.write(text)
            index.write(
                f"E{stats['blocks_written']:07d}\t{offset}\t{len(text.encode())}\t"
                f"{chrom}\t{start0}\t{span}\t{len(block_rows)}\n"
            )
            stats["blocks_written"] += 1
            stats["bases_written"] += span

    species_order = [args.species] + [
        name for name in spec.species if name != args.species
    ]
    (args.out_dir / "species.txt").write_text("\n".join(species_order) + "\n")
    (args.out_dir / "remap_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    print(f"wrote {fas_path} and {index_path}")


if __name__ == "__main__":
    main()

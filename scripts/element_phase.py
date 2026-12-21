"""Assign a codon phase to every genomic exon element.

An exon boundary can fall inside a codon, so a per-exon CDS is not necessarily a
multiple of three bases.  The element keeps every base (the splice junction must
stay intact), and this script records the offset of the core's first base inside
its codon:

    phase = (cumulative CDS offset of the exon's first base) % 3

Output: ``element_phase.parquet`` with one row per element block, keyed by the
element's genomic span, so downstream tools can recover the codon grid without
re-deriving the annotation.

Example
-------
    python scripts/element_phase.py \
      --elements data-root/raw/Amniota_exon64/elements.fas \
      --genes data-root/work/exon_work/genes.pkl \
      --out data-root/raw/Amniota_exon64/element_phase.parquet
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from metazoangpn.data.common import chrom_from_accession

FLANK = 64


def load_phases(path: Path, species: str = "Homo_sapiens") -> dict[tuple[str, int, int], int]:
    genes = pickle.loads(path.read_bytes())
    table = genes[species]
    phases: dict[tuple[str, int, int], int] = {}
    for entry in table.values():
        offset = 0
        for start, end, _ in entry["segs"]:
            phases[(entry["chrom"], start, end)] = offset % 3
            offset += end - start + 1
    return phases


def parse_header(header: str) -> tuple[str, str, str, int, int]:
    """Return (accession, chrom, strand, start, end); the pickle keys on accession."""
    _, rest = header.split(".", 1)
    accession, coords = rest.rsplit(":", 1)
    strand = accession[-1]
    acc = accession[:-1]
    start, end = coords.split("-")
    return acc, chrom_from_accession(acc) or acc, strand, int(start), int(end)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--genes", type=Path, required=True)
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--flank", type=int, default=FLANK)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    phases = load_phases(args.genes, args.query_species)

    rows = []
    index = -1
    header = None
    with args.elements.open("r") as handle:
        for line in handle:
            if line.startswith("###"):
                header = None
                index += 1
                continue
            if not line.startswith(">"):
                continue
            if header is not None:
                continue
            name = line[1:].split(".", 1)[0]
            if name != args.query_species:
                continue
            header = line[1:].strip()
            acc, chrom, strand, start, end = parse_header(header)
            core_lo, core_hi = start + args.flank, end - args.flank
            phase = phases.get((acc, core_lo, core_hi))
            rows.append({"index": index, "accession": acc, "chrom": chrom, "strand": strand,
                         "start": start, "end": end,
                         "core_lo": core_lo, "core_hi": core_hi,
                         "phase": phase})

    frame = pd.DataFrame(rows)
    frame["matched"] = frame["phase"].notna()
    frame["phase"] = frame["phase"].astype("Int64")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out, index=False)
    rate = frame["matched"].mean()
    print(f"elements: {len(frame)}  matched: {int(frame['matched'].sum())} ({rate:.1%})")
    print(frame["phase"].value_counts(dropna=False).to_string())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

"""Index the genomic exon-element FASTA by human chromosome coordinates.

Blocks are delimited by ``###``; the byte range of each block is stored so the
scorer can seek and parse a single element.  The human header gives the genomic
span (1-based inclusive), which is what variant lookups use.

Example
-------
    python benchmark/scripts/build_exon_index.py \
      --elements data-root/raw/Amniota_exon64/elements.fas \
      --out benchmark/data/scaffolds/exon64_index.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from metazoangpn.data.common import chrom_from_accession


def parse_header(header: str):
    species, rest = header.split(".", 1)
    accession, coords = rest.rsplit(":", 1)
    strand = accession[-1]
    start, end = coords.split("-")
    return species, accession[:-1], strand, int(start), int(end)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data = args.elements.read_bytes()
    rows = []
    cursor = data.find(b"###")
    while cursor >= 0:
        end = data.find(b"###", cursor + 3)
        stop = end if end >= 0 else len(data)
        block = data[cursor:stop]
        human = None
        for line in block.split(b"\n"):
            if not line.startswith(b">"):
                continue
            header = line[1:].decode("ascii", "replace").strip()
            if header.split(".", 1)[0] != args.query_species:
                continue
            try:
                _, accession, strand, start, finish = parse_header(header)
            except (ValueError, IndexError):
                continue
            chrom = chrom_from_accession(accession) or accession
            human = (chrom, start, finish, strand)
            break
        if human is not None:
            rows.append((*human, cursor, stop - cursor))
        cursor = end

    frame = pd.DataFrame(rows, columns=["chrom", "start", "end", "strand", "offset", "nbytes"])
    frame = frame.sort_values(["chrom", "start"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out, index=False)
    print(f"blocks: {len(frame)}  chroms: {frame.chrom.nunique()}")
    print(frame.head(2).to_string(index=False))


if __name__ == "__main__":
    main()

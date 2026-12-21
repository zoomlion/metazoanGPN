"""Extract protein FASTA (.pep) for longest/all CDS mRNAs from GFF + genome FASTA.

Used when a pre-extracted .pep file in a clade directory is truncated or missing
even though the species' genome and GFF annotations are complete.

Example:
    python scripts/extract_pep_from_gff.py \
      --genome data/rawGenomes/Equus_caballus.fa.gz \
      --gff data/Gff/Equus_caballus.gff \
      --out data/Pep/Equus_caballus.pep
"""

from __future__ import annotations

import argparse
import gzip
from collections import defaultdict
from pathlib import Path

COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")
CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


def translate(cds: str) -> str:
    cds = cds.upper()
    return "".join(CODON_TABLE.get(cds[i : i + 3], "X") for i in range(0, len(cds) - 2, 3))


def parse_gff(path: Path) -> dict[str, dict]:
    genes: dict[str, dict] = {}
    cds: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    with path.open() as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, _, feat, start, end, _, strand, phase, attrs = parts[:9]
            if feat == "mRNA":
                ident = None
                for field in attrs.split(";"):
                    if field.startswith("ID="):
                        ident = field[3:]
                        break
                if ident is not None:
                    genes[ident] = {"chrom": chrom, "strand": strand}
            elif feat == "CDS":
                parent = None
                for field in attrs.split(";"):
                    if field.startswith("Parent="):
                        parent = field[7:].split(",", 1)[0]
                        break
                if parent is None:
                    continue
                ph = int(phase) if phase in {"0", "1", "2"} else 0
                cds[parent].append((int(start), int(end), ph))
    keep: dict[str, dict] = {}
    for ident, entry in genes.items():
        segs = cds.get(ident)
        if not segs:
            continue
        entry["segs"] = sorted(segs, key=lambda x: x[0], reverse=entry["strand"] == "-")
        keep[ident] = entry
    return keep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genome", type=Path, required=True)
    parser.add_argument("--gff", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-aa", type=int, default=30)
    args = parser.parse_args()

    genes = parse_gff(args.gff)
    by_chrom: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for ident, entry in genes.items():
        for s, e, _ in entry["segs"]:
            by_chrom[entry["chrom"]].append((s - 1, e, ident))
    for chrom in by_chrom:
        by_chrom[chrom].sort()

    pieces: dict[str, list[str]] = defaultdict(list)
    opener = gzip.open if args.genome.suffix == ".gz" else open
    cur = None
    buf: list[str] = []
    intervals: list[tuple[int, int, str]] = []

    def flush() -> None:
        if cur is None or not intervals:
            return
        seq = "".join(buf).upper()
        for s, e, ident in intervals:
            pieces[ident].append(seq[s:e])

    with opener(args.genome, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                flush()
                buf = []
                cur = line[1:].split()[0]
                intervals = by_chrom.get(cur, [])
            else:
                buf.append(line.strip())
    flush()

    written = 0
    dropped_internal_stop = 0
    dropped_short = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for ident, entry in genes.items():
            chunks = pieces.get(ident)
            if not chunks:
                continue
            cds = "".join(chunks)
            if entry["strand"] == "-":
                cds = revcomp(cds)
            prot = translate(cds).rstrip("*")
            if len(prot) < args.min_aa:
                dropped_short += 1
                continue
            if "*" in prot:
                dropped_internal_stop += 1
                continue
            out.write(f">{ident}\n{prot}\n")
            written += 1

    print(
        f"parsed={len(genes)} written={written} "
        f"dropped_short={dropped_short} dropped_internal_stop={dropped_internal_stop}",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Build genomic splice-site element blocks (donor/acceptor windows).

For every phase-0 internal exon boundary of the human reference, take a 60 bp
genomic window straddling the exon/intron junction and align the orthologous
windows with MAFFT.  Blocks use the same ``###`` +
``>Species.Accession<strand>:start-end`` format as the CNE and CDS files.

Example
-------
    PYTHONPATH=src python scripts/build_splice_elements.py \
      --data /data01/zhengjiangmin/project/CNEfinding/CNET_pbs/Amniota/data \
      --species data-root/prepared-phylo-dist/Amniota_ext64_new/species.txt \
      --work /tmp/exon_work --out /tmp/elements_splice.fas --limit 2000
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from build_exon_elements import mafft, parse_pep, symbol_groups

FLANK = 30  # exonic + intronic bases each side -> 60 bp window


def boundaries(entry: dict) -> list[tuple[int, int]]:
    """Phase-0 internal exon boundaries as (cumulative CDS nt, genomic coord)."""
    out: list[tuple[int, int]] = []
    total = 0
    segs = entry["segs"]
    for index in range(len(segs) - 1):
        start, end, _ = segs[index]
        total += end - start + 1
        if total % 3:
            continue
        # 3' end of the exon in genomic coordinates
        out.append((total, end if entry["strand"] == "+" else start))
    return out


def window(coord: int, strand: str) -> tuple[int, int]:
    """1-based inclusive window straddling the junction."""
    if strand == "+":
        return coord - FLANK + 1, coord + FLANK
    return coord - FLANK, coord + FLANK - 1


def extract_windows(
    genome_path: Path, requests: list[tuple[str, str, int, int]]
) -> dict[tuple[str, int], str]:
    """Stream a genome once; ``requests`` = (ident, chrom, lo, hi) 1-based."""
    by_chrom: dict[str, list[tuple[int, int, str, int]]] = defaultdict(list)
    for ident, chrom, lo, hi in requests:
        by_chrom[chrom].append((lo - 1, hi, ident, lo))
    for chrom in by_chrom:
        by_chrom[chrom].sort()

    found: dict[tuple[str, int], str] = {}
    opener = gzip.open if genome_path.suffix == ".gz" else open
    current: str | None = None
    buf: list[str] = []
    intervals: list[tuple[int, int, str, int]] = []

    def flush() -> None:
        if current is None or current not in by_chrom:
            return
        seq = "".join(buf).upper()
        for start, end, ident, lo in intervals:
            found[(ident, lo)] = seq[start:end]

    with opener(genome_path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                flush()
                buf = []
                current = line[1:].split()[0]
                intervals = by_chrom.get(current, [])
            else:
                buf.append(line.strip())
    flush()
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-species", type=int, default=4)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    species = [line.strip() for line in args.species.read_text().splitlines() if line.strip()]
    genes = pickle.loads((args.work / "genes.pkl").read_bytes())
    peps = {sp: parse_pep(args.data / "Pep" / f"{sp}.pep") for sp in genes}
    groups = [
        (h, m) for h, m in symbol_groups(genes, peps).items() if len(m) + 1 >= args.min_species
    ]
    groups.sort(key=lambda g: (-len(g[1]), g[0]))
    if args.limit:
        groups = groups[: args.limit]
    print(f"groups: {len(groups)}", flush=True)

    # 1) plan: (human, boundary index) -> {species: (ident, lo, hi, strand, chrom)}
    plan: list[tuple[str, int, dict[str, tuple]]] = []
    requests: dict[str, list[tuple[str, str, int, int]]] = defaultdict(list)
    for human, mapping in groups:
        roster = {"Homo_sapiens": human, **mapping}
        ref_bounds = boundaries(genes["Homo_sapiens"][human])
        per_species = {sp: boundaries(genes[sp][ident]) for sp, ident in roster.items()}
        for b_index, (codon, _) in enumerate(ref_bounds):
            chosen: dict[str, tuple] = {}
            for sp, ident in roster.items():
                entry = genes[sp][ident]
                best = None
                for c, g in per_species[sp]:
                    if abs(c - codon) <= 3:
                        best = g
                        break
                if best is None:
                    continue
                lo, hi = window(best, entry["strand"])
                chosen[sp] = (ident, lo, hi, entry["strand"], entry["chrom"])
                requests[sp].append((ident, entry["chrom"], lo, hi))
            if len(chosen) >= args.min_species:
                plan.append((human, b_index, chosen))
    print(f"planned splice elements: {len(plan)}", flush=True)

    # 2) extract windows per species (one genome pass each, in parallel)
    seqs: dict[str, dict[tuple[str, int], str]] = {}
    jobs = []
    for sp, reqs in requests.items():
        genome = args.data / "rawGenomes" / f"{sp}.fa.gz"
        if genome.exists():
            jobs.append((sp, reqs, genome))
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
        futures = [(sp, pool.submit(extract_windows, genome, reqs)) for sp, reqs, genome in jobs]
        for sp, future in futures:
            seqs[sp] = future.result()
            print(f"  windows {sp}: {len(seqs[sp])}", flush=True)

    # 3) align each element and write
    written = 0
    hist: dict[int, int] = defaultdict(int)
    lengths: list[int] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("")
    for human, b_index, chosen in plan:
        rows: list[tuple[str, str]] = []
        headers: dict[str, tuple[str, int]] = {}
        for sp, (ident, lo, hi, strand, chrom) in chosen.items():
            seq = seqs.get(sp, {}).get((ident, lo))
            if not seq or len(seq) != 2 * FLANK:
                continue
            rows.append((sp, seq))
            headers[sp] = (f"{sp}.{chrom}{strand}:{lo}-{hi}", 0)
        if len(rows) < args.min_species:
            continue
        try:
            aligned = mafft(rows, args.work, f"splice_{written}")
        except Exception:
            continue
        block = [(headers[sp][0], aligned[sp]) for sp, _ in rows if sp in aligned]
        if len(block) < args.min_species:
            continue
        length = len(block[0][1])
        block = [(h, s) for h, s in block if len(s) == length]
        if len(block) < args.min_species:
            continue
        written += 1
        hist[len(block)] += 1
        lengths.append(length)
        with args.out.open("a") as handle:
            handle.write("###\n")
            for header, seq in block:
                handle.write(f">{header}\n{seq}\n")

    report = {
        "planned": len(plan),
        "written": written,
        "species_hist": {str(k): v for k, v in sorted(hist.items())},
        "length": {
            "median": float(np.median(lengths)) if lengths else 0.0,
            "max": int(max(lengths)) if lengths else 0,
        },
    }
    (args.work / "splice_qa.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

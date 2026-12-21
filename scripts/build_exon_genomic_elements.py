"""Build genomic per-exon element blocks: intronic flanks + codon-aligned core.

Each CDS exon becomes one element::

    [extend bp upstream genomic flank] [codon-aligned CDS core] [extend bp downstream]

The core is cut from the existing protein-guided codon alignment
(``elements_exon.fas``), so it is frame-safe by construction; only the short
flanks are aligned here with FAMSA (19 x 64 bp, ~0.06 s per family).

Because the flanks are genomic, splice donor/acceptor motifs fall inside each
element, so a separate splice category is unnecessary.

Example
-------
    PYTHONPATH=src python scripts/build_exon_genomic_elements.py \
      --data /data01/zhengjiangmin/project/CNEfinding/CNET_pbs/Amniota/data \
      --elements data-root/raw/Amniota_exon/elements_exon.fas \
      --species data-root/prepared-phylo-dist/Amniota_ext64_new/species.txt \
      --work /tmp/exon_work --out /tmp/elements_exon64_pilot.fas --limit 2000
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import multiprocessing as mp
import os
import pickle
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


def famsa_align(rows: list[tuple[str, str]], work: Path) -> dict[str, str]:
    pid = os.getpid()
    tmpdir = work / f"flank_w{pid}"
    tmpdir.mkdir(parents=True, exist_ok=True)
    src, dst = tmpdir / "in.fa", tmpdir / "out.fa"
    src.write_text("".join(f">{k}\n{v}\n" for k, v in rows))
    proc = subprocess.run(["famsa", "-t", "1", str(src), str(dst)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-400:])
    out: dict[str, str] = {}
    name, chunks = None, []
    for line in dst.read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                out[name] = "".join(chunks)
            name = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line.strip())
    if name is not None:
        out[name] = "".join(chunks)
    return out


def split_header(header: str) -> tuple[str, str, str, int, int]:
    species, rest = header.split(".", 1)
    accession, coords = rest.rsplit(":", 1)
    strand = accession[-1]
    start, end = coords.split("-")
    return species, accession[:-1], strand, int(start), int(end)


def exon_offsets(entry: dict) -> tuple[list[int], list[int], list[tuple[int, int]]]:
    starts, ends, geo = [], [], []
    total = 0
    for start, end, _ in entry["segs"]:
        starts.append(total)
        total += end - start + 1
        ends.append(total)
        geo.append((start, end))
    return starts, ends, geo


def core_bounds(human_row: str, c0: int, c1: int) -> tuple[int, int] | None:
    """Alignment columns where residue c0 starts and residue c1 ends."""
    residue = 0
    start_col = None
    for col, char in enumerate(human_row):
        if char == "-":
            continue
        if residue == c0 and start_col is None:
            start_col = col
        residue += 1
        if residue == c1:
            return start_col, col + 1
    return None


def extract_flanks(genome_path: Path, requests: list[tuple[str, str, int, int]]) -> dict[str, str]:
    """requests: (key, chrom, lo, hi) 1-based inclusive."""
    by_chrom: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for key, chrom, lo, hi in requests:
        by_chrom[chrom].append((lo - 1, hi, key))
    for chrom in by_chrom:
        by_chrom[chrom].sort()

    found: dict[str, str] = {}
    opener = gzip.open if genome_path.suffix == ".gz" else open
    current = None
    buf: list[str] = []
    intervals: list[tuple[int, int, str]] = []

    def flush() -> None:
        if current is None or current not in by_chrom:
            return
        seq = "".join(buf).upper()
        for start, end, key in intervals:
            found[key] = seq[start:end]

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


def build_element(task) -> tuple[list[tuple[str, str]] | None, dict]:
    payload, work = task
    core, left, right, meta = payload
    if len(core) < 4:
        return None, {"dropped": 1}
    try:
        left_aln = famsa_align([(sp, left[sp]) for sp in core], work)
        right_aln = famsa_align([(sp, right[sp]) for sp in core], work)
    except Exception:
        return None, {"dropped_align": 1}

    blocks = []
    for sp in core:
        if sp not in left_aln or sp not in right_aln:
            continue
        chrom, strand, lo, hi = meta[sp]
        blocks.append((f"{sp}.{chrom}{strand}:{lo}-{hi}",
                       left_aln[sp] + core[sp] + right_aln[sp]))
    if len(blocks) < 4:
        return None, {"dropped": 1}
    length = len(blocks[0][1])
    blocks = [(h, s) for h, s in blocks if len(s) == length]
    if len(blocks) < 4:
        return None, {"dropped": 1}
    return blocks, {"written": 1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extend", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-species", type=int, default=4)
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()

    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    genes = pickle.loads((work / "genes.pkl").read_bytes())

    # (species, chrom, start, end) -> transcript id
    index = {sp: {} for sp in genes}
    for sp, table in genes.items():
        for ident, entry in table.items():
            key = (entry["chrom"], min(s for s, _, _ in entry["segs"]),
                   max(e for _, e, _ in entry["segs"]))
            index[sp].setdefault(key, ident)

    # read gene blocks and plan elements
    plans = []
    requests: dict[str, list[tuple[str, str, int, int]]] = defaultdict(list)
    n_blocks = 0
    unmatched = 0
    header_index: dict[str, tuple] = {}

    def finish_block(rows: dict[str, str]) -> None:
        nonlocal unmatched
        if not rows:
            return
        rows_headers = header_index
        # Prefer Homo_sapiens as exon-boundary guide when present; else use any
        # species in the block with a matched GFF entry (reference-free).
        anchor_sp = "Homo_sapiens" if "Homo_sapiens" in rows else next(iter(rows), None)
        if anchor_sp is None:
            unmatched += 1
            return
        h = rows_headers.get(anchor_sp)
        if h is None:
            unmatched += 1
            return
        _, chrom, strand, start, end = h
        h_ident = index.get(anchor_sp, {}).get((chrom, start, end))
        if h_ident is None:
            # Try another species in the block as anchor
            found_alt = None
            for cand_sp in rows:
                ch = rows_headers.get(cand_sp)
                if ch is None:
                    continue
                cid = index.get(cand_sp, {}).get((ch[1], ch[3], ch[4]))
                if cid is not None:
                    found_alt = (cand_sp, cid)
                    break
            if found_alt is None:
                unmatched += 1
                return
            anchor_sp, h_ident = found_alt
        anchor_seq = rows[anchor_sp]
        h_entry = genes[anchor_sp][h_ident]
        h_starts, h_ends, _ = exon_offsets(h_entry)

        species_rows = {}
        for sp, seq in rows.items():
            hdr = rows_headers.get(sp)
            if hdr is None:
                continue
            _, c, st, s0, e0 = hdr
            ident = index[sp].get((c, s0, e0))
            if ident is None:
                continue
            species_rows[sp] = (seq, genes[sp][ident], c, st)

        for exon_i, (c0, c1) in enumerate(zip(h_starts, h_ends)):
            bounds = core_bounds(anchor_seq, c0, c1)
            if bounds is None or bounds[1] - bounds[0] < 3:
                continue
            col0, col1 = bounds
            elem_key = f"{anchor_sp}:{h_ident}|{exon_i}"
            core, left, right, meta = {}, {}, {}, {}
            for sp, (seq, entry, c, st) in species_rows.items():
                s_starts, s_ends, s_geo = exon_offsets(entry)
                # match exons by exonic-range overlap (immune to upstream indels)
                h_len = c1 - c0
                match, best_overlap = None, 0.0
                for j, (a, b) in enumerate(zip(s_starts, s_ends)):
                    overlap = min(c1, b) - max(c0, a)
                    if overlap <= 0:
                        continue
                    frac = overlap / min(h_len, b - a)
                    if frac > best_overlap:
                        best_overlap, match = frac, j
                if match is None or best_overlap < 0.5:
                    continue
                gs, ge = s_geo[match]
                ext = args.extend
                if st == "+":
                    l_lo, l_hi = gs - ext, gs - 1
                    r_lo, r_hi = ge + 1, ge + ext
                else:
                    l_lo, l_hi = ge + 1, ge + ext
                    r_lo, r_hi = gs - ext, gs - 1
                if l_lo < 1 or r_lo < 1:
                    continue
                core[sp] = seq[col0:col1]
                requests[sp].append((f"{elem_key}|{sp}|L", c, l_lo, l_hi))
                requests[sp].append((f"{elem_key}|{sp}|R", c, r_lo, r_hi))
                meta[sp] = (c, st, min(l_lo, r_lo), max(l_hi, r_hi))
            if len(core) >= args.min_species:
                plans.append((core, meta, exon_i, elem_key))

    rows: dict[str, str] = {}
    header_index = {}
    name = None
    chunks: list[str] = []
    stopped = False
    with args.elements.open() as handle:
        for line in handle:
            if line.startswith("###"):
                if rows:
                    finish_block(rows)
                    n_blocks += 1
                    if args.limit and n_blocks >= args.limit:
                        stopped = True
                        break
                rows, header_index, name, chunks = {}, {}, None, []
                continue
            if line.startswith(">"):
                if name is not None:
                    rows[name] = "".join(chunks)
                name = line[1:].strip()
                hdr = split_header(name)
                name = hdr[0]  # key rows by species
                header_index[name] = hdr
                chunks = []
            else:
                chunks.append(line.strip())
    if not stopped and rows:
        finish_block(rows)
        n_blocks += 1

    print(f"gene blocks: {n_blocks}  planned exons: {len(plans)}  unmatched genes: {unmatched}",
          flush=True)

    # extract flanks (one genome pass per species)
    flank: dict[str, dict[str, str]] = {}
    jobs = []
    for sp, reqs in requests.items():
        genome = args.data / "rawGenomes" / f"{sp}.fa.gz"
        if genome.exists() and reqs:
            jobs.append((sp, reqs, genome))
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
        futures = [(sp, pool.submit(extract_flanks, genome, reqs)) for sp, reqs, genome in jobs]
        for sp, future in futures:
            flank[sp] = future.result()
            print(f"  flanks {sp}: {len(flank[sp])}", flush=True)

    # Free large GFF structures before spawning flank-alignment workers.
    # Rebind (rather than `del`) so closure refs drop cleanly and pass static analysis.
    genes = {}
    index = {}
    requests = defaultdict(list)
    gc.collect()

    aln_work = Path("/dev/shm/gpn_flank_aln") if Path("/dev/shm").is_dir() else work
    aln_work.mkdir(parents=True, exist_ok=True)

    # Assemble tasks while popping flanks so peak RAM stays minimal.
    tasks = []
    for core, meta, exon_i, elem_key in plans:
        left, right, kept = {}, {}, {}
        for sp in core:
            sp_flank = flank.get(sp)
            if sp_flank is None:
                continue
            lseq = sp_flank.pop(f"{elem_key}|{sp}|L", None)
            rseq = sp_flank.pop(f"{elem_key}|{sp}|R", None)
            if not lseq or not rseq or len(lseq) != args.extend or len(rseq) != args.extend:
                continue
            if meta[sp][1] == "-":
                lseq, rseq = revcomp(lseq), revcomp(rseq)
            left[sp], right[sp], kept[sp] = lseq, rseq, core[sp]
        if len(kept) < args.min_species:
            continue
        tasks.append(((kept, left, right, meta), aln_work))
    n_plans = len(plans)
    plans = []
    flank = {}
    gc.collect()

    print(f"tasks: {len(tasks)} (workers={args.workers}, tmp={aln_work})", flush=True)
    stats = {"written": 0, "dropped": 0, "dropped_align": 0,
             "species": defaultdict(int), "lengths": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    with args.out.open("w") as handle, ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        done = 0
        for blocks_out, info in pool.map(build_element, tasks, chunksize=32):
            done += 1
            for key in ("written", "dropped", "dropped_align"):
                stats[key] += info.get(key, 0)
            if blocks_out is not None:
                stats["species"][len(blocks_out)] += 1
                stats["lengths"].append(len(blocks_out[0][1]))
                handle.write("###\n")
                for header, seq in blocks_out:
                    handle.write(f">{header}\n{seq}\n")
            if done % 10000 == 0:
                print(f"  aligned {done}/{len(tasks)} (written={stats['written']})", flush=True)

    lengths = np.array(stats["lengths"]) if stats["lengths"] else np.array([0])
    report = {
        "gene_blocks": n_blocks,
        "planned_exons": n_plans,
        "tasks": len(tasks),
        "written": stats["written"],
        "dropped": stats["dropped"],
        "dropped_align": stats["dropped_align"],
        "species_hist": {str(k): v for k, v in sorted(stats["species"].items())},
        "length": {"median": float(np.median(lengths)),
                   "p10": float(np.percentile(lengths, 10)),
                   "p90": float(np.percentile(lengths, 90)),
                   "max": int(lengths.max())},
    }
    (work / "exon64_qa.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

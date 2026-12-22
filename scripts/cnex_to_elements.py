"""Convert CNEX assemble/<sp>/contigs.fa outputs into aligned element MSA FASTA.

Each contig header from CNEX has the form:
    ><cne_id>.<chrom>:<start>-<end>(<strand>)

For every CNE present in at least ``--min-species`` species, keeps the longest
contig per species, aligns the block with ``famsa -t 1`` in ``/dev/shm``, and
emits standard ``###``-delimited blocks:
    ><species>.<chrom><strand>:<start>-<end>

Coordinate integrity:
  - By default (``--min-col-species 0``), NO alignment columns are deleted
    from ``elements.fas``, so every sequence remains 100% lossless and keeps
    a 1-to-1 coordinate bijection with the genome.  Sparse-column trimming for
    training belongs strictly in ``elements_to_windows.py``.
  - When ``--ref-genome`` is provided (e.g. ``Homo_sapiens.fa.gz``), exact
    1-based inclusive coordinates are reconstructed by exact substring lookup
    within the CNEX search window (zero alignment, zero approximation) and
    written both to the FASTA header and to ``index.parquet``.

Example:
    python scripts/cnex_to_elements.py \
      --assemble data-root/work/Amniota50/cnex_out/assemble \
      --species data-root/work/Amniota50/species.txt \
      --ref-genome data-root/shared_species/rawGenomes/Homo_sapiens.fa.gz \
      --out data-root/raw/Amniota50_ext64/elements.fas \
      --workers 32
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import re
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_FAMSA_BIN = "famsa"
_TMP_ROOT = Path("/dev/shm/gpn_cnex_aln")
_MIN_COL_SPECIES = 0
_MIN_COL_FRAC = 0.0
_MIN_SPECIES = 4
_RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(_RC_TABLE)[::-1]


def refseq_to_chr(acc: str) -> str:
    """Map GRCh38 RefSeq chromosome accessions to UCSC ``chr*`` names."""
    m = re.match(r"NC_0*(\d+)\.\d+$", acc)
    if not m:
        return acc
    num = int(m.group(1))
    if 1 <= num <= 22:
        return f"chr{num}"
    if num == 23:
        return "chrX"
    if num == 24:
        return "chrY"
    if num == 12920:
        return "chrM"
    return acc


def load_ref_chroms(path: Path, needed: set[str]) -> dict[str, str]:
    """Load only ``needed`` chromosome sequences (uppercase) from FASTA / .fa.gz."""
    opener = gzip.open if str(path).endswith(".gz") else open
    seqs: dict[str, str] = {}
    cur: str | None = None
    buf: list[str] = []
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf).upper()
                    if len(seqs) == len(needed):
                        return seqs
                tok = line[1:].strip().split()[0]
                cur = tok if tok in needed else None
                buf = []
            elif cur is not None:
                buf.append(line.strip())
    if cur is not None:
        seqs[cur] = "".join(buf).upper()
    return seqs


def resolve_exact_coords(
    seq: str,
    chrom_seq: str,
    approx_start: int,
    approx_end: int,
    strand: str,
    pad: int = 500,
) -> tuple[int, int, str] | None:
    """Exact substring lookup of a CNEX contig inside its reference window.

    Returns 1-based inclusive ``(exact_start, exact_end, exact_strand)`` so
    ``exact_end - exact_start + 1 == len(seq)``, or ``None`` if not found.
    """
    q = seq.upper()
    qlen = len(q)
    if qlen == 0:
        return None
    win_lo = max(0, approx_start - 1 - pad)
    win_hi = min(len(chrom_seq), approx_end + pad)
    sub = chrom_seq[win_lo:win_hi]
    if strand == "-":
        candidates = ((revcomp(q), "-"), (q, "+"))
    else:
        candidates = ((q, "+"), (revcomp(q), "-"))
    for needle, st in candidates:
        idx = sub.find(needle)
        if idx >= 0:
            exact_start = win_lo + idx + 1
            exact_end = exact_start + qlen - 1
            return exact_start, exact_end, st
    return None


def _init_worker(
    famsa_bin: str, tmp_root: str, min_col_species: int, min_col_frac: float, min_species: int
) -> None:
    global _FAMSA_BIN, _TMP_ROOT, _MIN_COL_SPECIES, _MIN_COL_FRAC, _MIN_SPECIES
    _FAMSA_BIN = famsa_bin
    _TMP_ROOT = Path(tmp_root) / f"w_{os.getpid()}"
    _TMP_ROOT.mkdir(parents=True, exist_ok=True)
    _MIN_COL_SPECIES = min_col_species
    _MIN_COL_FRAC = min_col_frac
    _MIN_SPECIES = min_species


def parse_contig_header(header: str) -> tuple[str, str, str, str, str] | None:
    """Return (cne_id, chrom, start, end, strand) from CNEX header."""
    # Example: 7.NC_000007.14:118762426-118762750(+)
    try:
        cne_id, rest = header.split(".", 1)
        if rest.endswith(")"):
            idx = rest.rfind("(")
            strand = rest[idx + 1 : -1]
            rest = rest[:idx]
        else:
            strand = "+"
        chrom, coords = rest.rsplit(":", 1)
        start, end = coords.split("-", 1)
        return cne_id, chrom, start, end, strand
    except ValueError:
        return None


def align_block(rows: list[tuple[str, str]]) -> list[tuple[str, str]] | None:
    src = _TMP_ROOT / "in.fa"
    dst = _TMP_ROOT / "out.fa"
    src.write_text("".join(f">{h}\n{s}\n" for h, s in rows))
    proc = subprocess.run(
        [_FAMSA_BIN, "-t", "1", str(src), str(dst)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    out: list[tuple[str, str]] = []
    name: str | None = None
    chunks: list[str] = []
    for line in dst.read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                out.append((name, "".join(chunks).upper()))
            name = line[1:].strip()
            chunks = []
        else:
            chunks.append(line.strip())
    if name is not None:
        out.append((name, "".join(chunks).upper()))
    if len(out) < _MIN_SPECIES:
        return None
    aln_len = len(out[0][1])
    if aln_len == 0 or any(len(s) != aln_len for _, s in out):
        return None
    # Sparse column trimming is OFF by default so elements.fas remains 100% lossless
    # and preserves exact genomic coordinates.  Filter sparse columns in
    # elements_to_windows.py during training-window export instead.
    if _MIN_COL_SPECIES > 0:
        n_sp = len(out)
        thr = max(_MIN_COL_SPECIES, int(-(-_MIN_COL_FRAC * n_sp // 1)))
        seqs = [s for _, s in out]
        keep = [
            i for i in range(aln_len)
            if sum(1 for s in seqs if s[i] not in "-N.") >= thr
        ]
        if len(keep) < 50:
            return None
        out = [(h, "".join(s[i] for i in keep)) for h, s in out]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble", type=Path, required=True)
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-species", type=int, default=4)
    parser.add_argument("--min-col-species", type=int, default=0,
                        help="DEPRECATED for elements.fas: keep 0 (lossless) so coordinates stay exact; "
                             "pass sparse-col trimming to elements_to_windows.py instead")
    parser.add_argument("--min-col-frac", type=float, default=0.0)
    parser.add_argument("--max-len-ratio", type=float, default=3.0,
                        help="skip individual outlier contigs longer than this * median block length (0 disables)")
    parser.add_argument("--min-len", type=int, default=50)
    parser.add_argument("--max-len", type=int, default=2000)
    parser.add_argument("--ref-genome", type=Path, default=None,
                        help="optional reference genome FASTA(.gz) to reconstruct exact 1-based coordinates")
    parser.add_argument("--ref-species", default="Homo_sapiens")
    parser.add_argument("--ref-pad", type=int, default=500)
    parser.add_argument("--index-out", type=Path, default=None,
                        help="optional parquet index output (default: <out_dir>/index.parquet with --ref-genome)")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--famsa-bin", default="famsa")
    parser.add_argument("--tmp-dir", type=Path, default=Path("/dev/shm/gpn_cnex_aln"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.min_col_species > 0 and args.ref_genome is not None:
        print(
            "WARNING: --min-col-species > 0 drops real bases and breaks exact coordinates in index.parquet!",
            flush=True,
        )

    t0 = time.time()
    species = [l.strip() for l in args.species.read_text().splitlines() if l.strip()]

    # cne_id -> {sp: (header, seq)} keeping longest contig per species
    by_cne: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    n_contigs = 0
    for sp in species:
        fa = args.assemble / sp / "contigs.fa"
        if not fa.exists():
            print(f"WARNING: missing {fa}", flush=True)
            continue
        cur_meta = None
        chunks: list[str] = []

        def flush() -> None:
            nonlocal n_contigs
            if cur_meta is None:
                return
            seq = "".join(chunks)
            if len(seq) < args.min_len or len(seq) > args.max_len:
                return
            cne_id, chrom, start, end, strand = cur_meta
            hdr = f"{sp}.{chrom}{strand}:{start}-{end}"
            prev = by_cne[cne_id].get(sp)
            if prev is None or len(seq) > len(prev[1]):
                by_cne[cne_id][sp] = (hdr, seq)
                if prev is None:
                    n_contigs += 1

        with fa.open() as fh:
            for line in fh:
                if line.startswith(">"):
                    flush()
                    cur_meta = parse_contig_header(line[1:].strip().split()[0])
                    chunks = []
                else:
                    chunks.append(line.strip())
        flush()

    blocks = []
    n_outlier_dropped = 0
    for v in by_cne.values():
        if len(v) < args.min_species:
            continue
        items = list(v.values())
        if args.max_len_ratio > 0 and len(items) >= 4:
            lens = sorted(len(s) for _, s in items)
            med = lens[len(lens) // 2]
            cap = max(med * args.max_len_ratio, med + 150)
            kept = [(h, s) for h, s in items if len(s) <= cap]
            n_outlier_dropped += len(items) - len(kept)
            items = kept
        if len(items) >= args.min_species:
            blocks.append(items)
    by_cne.clear()
    blocks.sort(key=len, reverse=True)
    if args.limit:
        blocks = blocks[: args.limit]

    # Exact substring coordinate reconstruction for ref_species (lossless, zero alignment).
    ref_total = 0
    ref_exact_matched = 0
    ref_unmatched = 0
    exact_ref_hdrs: set[str] = set()
    ref_prefix = f"{args.ref_species}."
    hdr_pat = re.compile(rf"^{re.escape(args.ref_species)}\.([^:+\-]+)([+-]):(\d+)-(\d+)$")
    if args.ref_genome is not None and args.ref_species in species:
        needed: set[str] = set()
        for items in blocks:
            for h, _ in items:
                if h.startswith(ref_prefix):
                    m = hdr_pat.match(h)
                    if m:
                        needed.add(m.group(1))
        if needed:
            t_ref = time.time()
            ref_seqs = load_ref_chroms(args.ref_genome, needed)
            print(
                f"loaded {len(ref_seqs)}/{len(needed)} reference chroms from {args.ref_genome} "
                f"({time.time()-t_ref:.1f}s)",
                flush=True,
            )
            for bi, items in enumerate(blocks):
                new_items = None
                for ii, (h, s) in enumerate(items):
                    if not h.startswith(ref_prefix):
                        continue
                    m = hdr_pat.match(h)
                    if not m:
                        continue
                    ref_total += 1
                    acc, strd, st_s, en_s = m.groups()
                    chrom_seq = ref_seqs.get(acc)
                    hit = (
                        resolve_exact_coords(s, chrom_seq, int(st_s), int(en_s), strd, pad=args.ref_pad)
                        if chrom_seq is not None else None
                    )
                    if hit is not None:
                        es, ee, est = hit
                        new_h = f"{args.ref_species}.{acc}{est}:{es}-{ee}"
                        if new_items is None:
                            new_items = list(items)
                        new_items[ii] = (new_h, s)
                        exact_ref_hdrs.add(new_h)
                        ref_exact_matched += 1
                    else:
                        ref_unmatched += 1
                if new_items is not None:
                    blocks[bi] = new_items
            ref_seqs.clear()
            print(
                f"exact ref coords ({args.ref_species}): matched={ref_exact_matched:,}/{ref_total:,} "
                f"unmatched={ref_unmatched:,}",
                flush=True,
            )

    print(
        f"loaded {n_contigs:,} contigs (dropped {n_outlier_dropped:,} length outliers) "
        f"-> {len(blocks):,} CNE blocks >= {args.min_species} species ({time.time()-t0:.1f}s)",
        flush=True,
    )

    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    written = 0
    dropped = 0
    sp_hist: dict[int, int] = defaultdict(int)
    index_rows: list[tuple[str, int, int, str, int]] = []
    byte_offset = 0
    t1 = time.time()

    with (
        args.out.open("wb") as out_fh,
        ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(args.famsa_bin, str(args.tmp_dir), args.min_col_species, args.min_col_frac, args.min_species),
        ) as pool,
    ):
        for done, res in enumerate(pool.map(align_block, blocks, chunksize=64), 1):
            if res is None:
                dropped += 1
            else:
                written += 1
                sp_hist[len(res)] += 1
                block_offset = byte_offset
                chunk = "###\n" + "".join(f">{h}\n{s}\n" for h, s in res)
                raw = chunk.encode("ascii")
                out_fh.write(raw)
                byte_offset += len(raw)
                if args.ref_genome is not None:
                    for h, _ in res:
                        if h in exact_ref_hdrs:
                            m = hdr_pat.match(h)
                            if m:
                                acc, strd, st_s, en_s = m.groups()
                                index_rows.append(
                                    (refseq_to_chr(acc), int(st_s), int(en_s), strd, block_offset)
                                )
                            break
            if done % 10000 == 0:
                print(
                    f"  aligned {done:,}/{len(blocks):,} (written={written:,}, {time.time()-t1:.1f}s)",
                    flush=True,
                )

    index_path = args.index_out or (args.out.parent / "index.parquet" if args.ref_genome else None)
    if index_path is not None and index_rows:
        import pandas as pd

        index_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            index_rows, columns=["chrom", "start", "end", "strand", "offset"]
        ).to_parquet(index_path, index=False)
        print(f"wrote {len(index_rows):,} exact index rows -> {index_path}", flush=True)

    report = {
        "blocks_input": len(blocks),
        "written": written,
        "dropped": dropped,
        "min_species": args.min_species,
        "min_col_species": args.min_col_species,
        "ref_species": args.ref_species if args.ref_genome else None,
        "ref_total": ref_total,
        "ref_exact_matched": ref_exact_matched,
        "ref_unmatched": ref_unmatched,
        "elapsed_sec": round(time.time() - t0, 2),
        "species_hist": {str(k): v for k, v in sorted(sp_hist.items())},
    }
    qa_path = args.out.parent / "cnex_qa.json"
    qa_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

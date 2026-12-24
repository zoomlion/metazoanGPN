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
      --out data-root/raw/Amniota50_cne64/elements.fas \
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


def _resolve_species_streaming(payload: tuple[str, str, dict[str, list[tuple[int, int, str, int, int, str]]], int]):
    """Stream one species genome (.fa/.fa.gz) once and resolve exact 1-based coords + strand.

    ``queries_by_acc[acc]`` holds ``(bi, ii, seq, approx_start, approx_end, strand)``.
    Frees each chromosome immediately after matching its queries so peak RAM is 1 chrom.
    """
    sp, genome_path, queries_by_acc, pad = payload
    path = Path(genome_path)
    opener = gzip.open if str(path).endswith(".gz") else open
    updates: list[tuple[int, int, str]] = []
    matched = 0
    unmatched = 0
    flipped = 0
    resolved_accs: set[str] = set()
    needed = set(queries_by_acc.keys())
    cur: str | None = None
    buf: list[str] = []

    def flush() -> None:
        nonlocal matched, unmatched, flipped
        if cur is None or cur not in queries_by_acc:
            return
        chrom_seq = "".join(buf).upper()
        for bi, ii, seq, st, en, strd in queries_by_acc[cur]:
            hit = resolve_exact_coords(seq, chrom_seq, st, en, strd, pad=pad)
            if hit is not None:
                es, ee, est = hit
                updates.append((bi, ii, f"{sp}.{cur}{est}:{es}-{ee}"))
                matched += 1
                if est != strd:
                    flipped += 1
            else:
                unmatched += 1
        resolved_accs.add(cur)

    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                flush()
                if len(resolved_accs) == len(needed):
                    break
                tok = line[1:].strip().split()[0]
                cur = tok if (tok in needed and tok not in resolved_accs) else None
                buf = []
            elif cur is not None:
                buf.append(line.strip())
    if cur is not None and cur not in resolved_accs:
        flush()

    for acc in needed - resolved_accs:
        unmatched += len(queries_by_acc[acc])
    return sp, updates, matched, unmatched, flipped


def _init_worker(
    aligner: str,
    aligner_bin: str,
    mafft_retree: int,
    tmp_root: str,
    min_col_species: int,
    min_col_frac: float,
    min_species: int,
) -> None:
    global _ALIGNER, _ALIGNER_BIN, _MAFFT_RETREE, _TMP_ROOT, _MIN_COL_SPECIES, _MIN_COL_FRAC, _MIN_SPECIES
    _ALIGNER = aligner
    _ALIGNER_BIN = aligner_bin
    _MAFFT_RETREE = int(mafft_retree)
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


DISTTBFAST_FLAGS = (
    "-q", "0", "-E", "1", "-V", "-1.53", "-s", "0.0", "-W", "6",
    "-O", "-C", "1-1", "-D", "-b", "62", "-g", "0",
    "-f", "-1.53", "-Q", "100.0", "-h", "0", "-F", "-X", "0.1", "-x", "100",
)


def align_block(rows: list[tuple[str, str]]) -> list[tuple[str, str]] | None:
    src = _TMP_ROOT / "in.fa"
    src.write_text("".join(f">{h}\n{s}\n" for h, s in rows))
    if _ALIGNER == "disttbfast":
        proc = subprocess.run(
            [_ALIGNER_BIN, *DISTTBFAST_FLAGS, "-i", str(src)],
            cwd=str(_TMP_ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return None
        text = proc.stdout
    elif _ALIGNER == "mafft":
        env = dict(os.environ, TMPDIR=str(_TMP_ROOT))
        proc = subprocess.run(
            [_ALIGNER_BIN, "--nuc", "--retree", str(_MAFFT_RETREE), "--maxiterate", "0", "--quiet", "--thread", "1", str(src)],
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return None
        text = proc.stdout
    else:
        dst = _TMP_ROOT / "out.fa"
        proc = subprocess.run(
            [_ALIGNER_BIN, "-t", "1", str(src), str(dst)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return None
        text = dst.read_text()
    out: list[tuple[str, str]] = []
    name: str | None = None
    chunks: list[str] = []
    for line in text.splitlines():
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


def is_low_complexity(seq: str, min_4mer_ratio: float = 0.25) -> bool:
    """Flag simple tandem repeats (e.g. GTGGTGGTGG / GAAGAGAG) via distinct 4-mer diversity."""
    s = seq.upper()
    n = len(s) - 3
    if n <= 0:
        return True
    # Fraction of 'N' / ambiguous bases > 0.2 also unusable
    if s.count("N") > 0.2 * len(s):
        return True
    distinct = len({s[i : i + 4] for i in range(n) if "N" not in s[i : i + 4]})
    denom = min(n, 256)
    return (distinct / denom) < min_4mer_ratio


def filter_homolog_cluster(
    items: list[tuple[str, str]],
    k: int = 11,
    min_shared: int = 3,
) -> list[tuple[str, str]]:
    """Keep only contigs belonging to the largest connected component sharing >= min_shared k-mers.

    Uses an inverted k-mer index so runtime is linear in total sequence length per block.
    """
    n = len(items)
    if n <= 2 or min_shared <= 0:
        return items
    inv: dict[str, list[int]] = defaultdict(list)
    for i, (_, seq) in enumerate(items):
        s = seq.upper()
        if len(s) < k:
            continue
        seen_k = {s[j : j + k] for j in range(len(s) - k + 1) if "N" not in s[j : j + k]}
        for km in seen_k:
            inv[km].append(i)
    shared: dict[tuple[int, int], int] = defaultdict(int)
    for idxs in inv.values():
        m = len(idxs)
        if m < 2 or m > n:
            continue
        for a in range(m):
            ia = idxs[a]
            for b in range(a + 1, m):
                ib = idxs[b]
                shared[(ia, ib) if ia < ib else (ib, ia)] += 1
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (ia, ib), cnt in shared.items():
        if cnt >= min_shared:
            ra, rb = find(ia), find(ib)
            if ra != rb:
                parent[ra] = rb
    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    best = max(comps.values(), key=len)
    if len(best) == n:
        return items
    keep = set(best)
    return [items[i] for i in range(n) if i in keep]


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
    parser.add_argument("--max-len-ratio", type=float, default=2.0,
                        help="skip outlier contigs longer than max(this*median, median+100) (0 disables)")
    parser.add_argument("--min-len-ratio", type=float, default=0.5,
                        help="skip truncated outlier contigs shorter than this*median (0 disables)")
    parser.add_argument("--min-4mer-ratio", type=float, default=0.25,
                        help="drop low-complexity repeat contigs below this distinct 4-mer ratio (0 disables)")
    parser.add_argument("--homolog-k", type=int, default=11,
                        help="k-mer size for largest homologous cluster filter")
    parser.add_argument("--homolog-min-shared", type=int, default=3,
                        help="min shared k-mers to link two contigs in same block (0 disables)")
    parser.add_argument("--min-len", type=int, default=50)
    parser.add_argument("--max-len", type=int, default=2000)
    parser.add_argument("--ref-genome", type=Path, default=None,
                        help="optional reference genome FASTA(.gz) to reconstruct exact 1-based coordinates")
    parser.add_argument("--genome-dir", type=Path, default=None,
                        help="optional directory of <species>.fa.gz to fix exact 1-based coords & strand for ALL species in parallel")
    parser.add_argument("--ref-species", default="Homo_sapiens")
    parser.add_argument("--ref-pad", type=int, default=500)
    parser.add_argument("--index-out", type=Path, default=None,
                        help="optional parquet index output (default: <out_dir>/index.parquet with --ref-genome)")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--aligner", choices=("disttbfast", "mafft", "famsa"), default="mafft",
                        help="DNA MSA tool (disttbfast=8.8x faster direct MAFFT --nuc C binary; famsa uses protein MIQS matrix!)")
    parser.add_argument("--disttbfast-bin", default="disttbfast")
    parser.add_argument("--mafft-bin", default="mafft")
    parser.add_argument("--mafft-retree", type=int, default=2,
                        help="MAFFT --retree setting (1=fastest, 2=default balanced)")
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
    n_lowcomp_dropped = 0
    n_cluster_dropped = 0
    n_outlier_dropped = 0
    for v in by_cne.values():
        if len(v) < args.min_species:
            continue
        items = list(v.values())
        if args.min_4mer_ratio > 0:
            kept = [(h, s) for h, s in items if not is_low_complexity(s, args.min_4mer_ratio)]
            n_lowcomp_dropped += len(items) - len(kept)
            items = kept
        if len(items) < args.min_species:
            continue
        if (args.max_len_ratio > 0 or args.min_len_ratio > 0) and len(items) >= 4:
            lens = sorted(len(s) for _, s in items)
            med = lens[len(lens) // 2]
            hi_cap = max(med * args.max_len_ratio, med + 100) if args.max_len_ratio > 0 else float("inf")
            lo_cap = med * args.min_len_ratio if args.min_len_ratio > 0 else 0.0
            kept = [(h, s) for h, s in items if lo_cap <= len(s) <= hi_cap]
            n_outlier_dropped += len(items) - len(kept)
            items = kept
        if len(items) < args.min_species:
            continue
        if args.homolog_min_shared > 0 and len(items) >= 4:
            kept = filter_homolog_cluster(items, k=args.homolog_k, min_shared=args.homolog_min_shared)
            n_cluster_dropped += len(items) - len(kept)
            items = kept
        if len(items) >= args.min_species:
            blocks.append(items)
    by_cne.clear()
    blocks.sort(key=len, reverse=True)
    if args.limit:
        blocks = blocks[: args.limit]

    # Exact substring coordinate & strand reconstruction (lossless, streaming 1 chrom/worker).
    ref_total = 0
    ref_exact_matched = 0
    ref_unmatched = 0
    all_exact_matched = 0
    all_exact_unmatched = 0
    all_strand_flipped = 0
    exact_ref_hdrs: set[str] = set()
    any_hdr_pat = re.compile(r"^([^.]+)\.([^:+\-]+)([+-]):(\d+)-(\d+)$")

    coord_tasks = []
    if args.genome_dir is not None or args.ref_genome is not None:
        by_sp: dict[str, dict[str, list[tuple[int, int, str, int, int, str]]]] = defaultdict(lambda: defaultdict(list))
        for bi, items in enumerate(blocks):
            for ii, (h, s) in enumerate(items):
                m = any_hdr_pat.match(h)
                if not m:
                    continue
                sp, acc, strd, st_s, en_s = m.groups()
                if args.genome_dir is None and sp != args.ref_species:
                    continue
                by_sp[sp][acc].append((bi, ii, s, int(st_s), int(en_s), strd))
        for sp, qmap in by_sp.items():
            gp = None
            if sp == args.ref_species and args.ref_genome is not None and args.ref_genome.exists():
                gp = args.ref_genome
            elif args.genome_dir is not None:
                cand = args.genome_dir / f"{sp}.fa.gz"
                if not cand.exists():
                    cand = args.genome_dir / f"{sp}.fa"
                if cand.exists():
                    gp = cand
            if gp is not None:
                coord_tasks.append((sp, str(gp), dict(qmap), args.ref_pad))
        if coord_tasks:
            t_ref = time.time()
            n_cw = min(len(coord_tasks), max(1, min(args.workers, 32)))
            with ProcessPoolExecutor(max_workers=n_cw) as cpool:
                for sp, updates, m_cnt, u_cnt, f_cnt in cpool.map(_resolve_species_streaming, coord_tasks):
                    all_exact_matched += m_cnt
                    all_exact_unmatched += u_cnt
                    all_strand_flipped += f_cnt
                    if sp == args.ref_species:
                        ref_exact_matched += m_cnt
                        ref_unmatched += u_cnt
                        ref_total += m_cnt + u_cnt
                    for bi, ii, new_h in updates:
                        _, old_s = blocks[bi][ii]
                        blocks[bi][ii] = (new_h, old_s)
                        if sp == args.ref_species:
                            exact_ref_hdrs.add(new_h)
            print(
                f"exact coords ({len(coord_tasks)} species, {time.time()-t_ref:.1f}s): "
                f"matched={all_exact_matched:,} unmatched={all_exact_unmatched:,} strand_fixed={all_strand_flipped:,} "
                f"| {args.ref_species}={ref_exact_matched:,}/{ref_total:,}",
                flush=True,
            )

    print(
        f"loaded {n_contigs:,} contigs (dropped lowcomp={n_lowcomp_dropped:,} "
        f"unrelated_cluster={n_cluster_dropped:,} len_outlier={n_outlier_dropped:,}) "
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
            initargs=(
                args.aligner,
                args.disttbfast_bin if args.aligner == "disttbfast" else (args.mafft_bin if args.aligner == "mafft" else args.famsa_bin),
                args.mafft_retree,
                str(args.tmp_dir),
                args.min_col_species,
                args.min_col_frac,
                args.min_species,
            ),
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
                            m = any_hdr_pat.match(h)
                            if m:
                                _, acc, strd, st_s, en_s = m.groups()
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
        "ref_species": args.ref_species if (args.ref_genome or args.genome_dir) else None,
        "ref_total": ref_total,
        "ref_exact_matched": ref_exact_matched,
        "ref_unmatched": ref_unmatched,
        "all_exact_matched": all_exact_matched,
        "all_exact_unmatched": all_exact_unmatched,
        "all_strand_flipped": all_strand_flipped,
        "elapsed_sec": round(time.time() - t0, 2),
        "species_hist": {str(k): v for k, v in sorted(sp_hist.items())},
    }
    qa_path = args.out.parent / "cnex_qa.json"
    qa_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

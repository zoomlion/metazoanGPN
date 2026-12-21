"""Convert CNEX assemble/<sp>/contigs.fa outputs into aligned element MSA FASTA.

Each contig header from CNEX has the form:
    ><cne_id>.<chrom>:<start>-<end>(<strand>)

For every CNE present in at least ``--min-species`` species, keeps the longest
contig per species, aligns the block with ``famsa -t 1`` in ``/dev/shm``, and
emits standard ``###``-delimited blocks:
    ><species>.<chrom><strand>:<start>-<end>

Example:
    python scripts/cnex_to_elements.py \
      --assemble data-root/work/Amniota50/cnex_out/assemble \
      --species data-root/work/Amniota50/species.txt \
      --out data-root/raw/Amniota50_ext64/elements.fas \
      --workers 32
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_FAMSA_BIN = "famsa"
_TMP_ROOT = Path("/dev/shm/gpn_cnex_aln")
_MIN_COL_SPECIES = 4
_MIN_COL_FRAC = 0.25
_MIN_SPECIES = 4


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
    # Trim/drop overhang & sparse insertion columns so a few long contigs cannot
    # inflate the entire block into mostly gaps.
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
    parser.add_argument("--min-col-species", type=int, default=4,
                        help="drop alignment columns with fewer than max(this, ceil(min_col_frac * n_sp)) bases")
    parser.add_argument("--min-col-frac", type=float, default=0.25)
    parser.add_argument("--max-len-ratio", type=float, default=3.0,
                        help="skip individual outlier contigs longer than this * median block length (0 disables)")
    parser.add_argument("--min-len", type=int, default=50)
    parser.add_argument("--max-len", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--famsa-bin", default="famsa")
    parser.add_argument("--tmp-dir", type=Path, default=Path("/dev/shm/gpn_cnex_aln"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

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
    t1 = time.time()

    with (
        args.out.open("w") as out_fh,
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
                out_fh.write("###\n")
                for h, s in res:
                    out_fh.write(f">{h}\n{s}\n")
            if done % 10000 == 0:
                print(
                    f"  aligned {done:,}/{len(blocks):,} (written={written:,}, {time.time()-t1:.1f}s)",
                    flush=True,
                )

    report = {
        "blocks_input": len(blocks),
        "written": written,
        "dropped": dropped,
        "min_species": args.min_species,
        "elapsed_sec": round(time.time() - t0, 2),
        "species_hist": {str(k): v for k, v in sorted(sp_hist.items())},
    }
    qa_path = args.out.parent / "cnex_qa.json"
    qa_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

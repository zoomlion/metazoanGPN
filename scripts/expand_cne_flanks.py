"""Expand verified CNE element MSAs with wider outer genomic flanks.

Reads an existing lossless ``elements.fas`` (whose headers carry exact 1-based
inclusive coordinates ``>Species.Chrom<strand>:start-end``), extracts ``--extend``
bp on each side outside every species' CNE core directly from ``rawGenomes``,
verifies exact coordinate match against the ungapped core sequence (padding the
rare unmatched rows with ``-`` gaps rather than risking mis-glued sequence),
aligns left and right flanks with ``disttbfast`` pinned to a 9-bp core-edge
consensus anchor, and trims divergent outer pseudo-alignment tails via symmetric
21-bp leave-one-out consensus (updating genomic coordinates losslessly).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gc
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from build_exon_genomic_elements import (
    _core_consensus_edge,
    _drop_all_gap_cols,
    _strip_anchor,
    _trim_flank_row_counts,
    align_dna,
    clean_and_realign_flank,
    revcomp,
    split_header,
)


def _extract_cne_flanks_for_species(payload):
    """Stream one species genome once, verifying core exactness and fetching L/R flanks."""
    sp, genome_path, reqs, ext = payload
    by_chrom: dict[str, list[tuple[int, int, str, int, str]]] = defaultdict(list)
    for bid, chrom, strand, lo, hi, core_ng in reqs:
        by_chrom[chrom].append((lo, hi, strand, bid, core_ng))

    out: dict[int, tuple[str, str]] = {}
    matched = 0
    unmatched = 0
    opener = gzip.open if str(genome_path).endswith(".gz") else open
    cur: str | None = None
    buf: list[str] = []

    def flush() -> None:
        nonlocal matched, unmatched
        if cur is None or cur not in by_chrom:
            return
        chrom_seq = "".join(buf).upper()
        clen = len(chrom_seq)
        for lo, hi, strand, bid, core_ng in by_chrom[cur]:
            if lo < 1 or hi > clen or (hi - lo + 1) != len(core_ng):
                unmatched += 1
                continue
            g_core = chrom_seq[lo - 1 : hi]
            if strand == "-":
                g_core = revcomp(g_core)
            if g_core != core_ng:
                unmatched += 1
                continue
            if strand == "+":
                l_lo, l_hi = lo - ext, lo - 1
                r_lo, r_hi = hi + 1, hi + ext
                if l_lo < 1 or r_hi > clen:
                    unmatched += 1
                    continue
                lseq = chrom_seq[l_lo - 1 : l_hi]
                rseq = chrom_seq[r_lo - 1 : r_hi]
            else:
                l_lo, l_hi = hi + 1, hi + ext
                r_lo, r_hi = lo - ext, lo - 1
                if r_lo < 1 or l_hi > clen:
                    unmatched += 1
                    continue
                lseq = revcomp(chrom_seq[l_lo - 1 : l_hi])
                rseq = revcomp(chrom_seq[r_lo - 1 : r_hi])
            if len(lseq) == ext and len(rseq) == ext:
                out[bid] = (lseq, rseq)
                matched += 1
            else:
                unmatched += 1

    with opener(genome_path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                flush()
                tok = line[1:].strip().split()[0]
                cur = tok if tok in by_chrom else None
                buf = []
            elif cur is not None:
                buf.append(line.strip())
    flush()
    return sp, out, matched, unmatched


def _expand_one(task) -> tuple[list[tuple[str, str]] | None, dict]:
    (
        core,
        meta,
        left_raw,
        right_raw,
        aln_work,
        aligner,
        aligner_bin,
        mafft_retree,
        anchor_bp,
        flank_trim_thr,
        protect_proximal,
        max_flank_ratio,
    ) = task
    all_sps = list(core.keys())
    flank_sps = [sp for sp in all_sps if sp in left_raw and sp in right_raw]
    if len(flank_sps) < 4:
        # Preserve original clean core unchanged if too few flanks verified
        return [
            (f"{sp}.{meta[sp][0]}{meta[sp][1]}:{meta[sp][2]}-{meta[sp][3]}", core[sp])
            for sp in all_sps
        ], {"kept_core_only": 1, "len": len(core[all_sps[0]])}

    anchor_l = _core_consensus_edge(core, "left", anchor_bp) if anchor_bp > 0 else ""
    anchor_r = _core_consensus_edge(core, "right", anchor_bp) if anchor_bp > 0 else ""
    try:
        left_aln, trim_l = clean_and_realign_flank(
            {sp: left_raw[sp] for sp in flank_sps}, anchor_l, "left", aln_work,
            aligner, aligner_bin, mafft_retree, flank_trim_thr, protect_proximal,
            min_run=8, row_min_agree=0.45, allow_full_gap=True, realign=True,
        )
        right_aln, trim_r = clean_and_realign_flank(
            {sp: right_raw[sp] for sp in flank_sps}, anchor_r, "right", aln_work,
            aligner, aligner_bin, mafft_retree, flank_trim_thr, protect_proximal,
            min_run=8, row_min_agree=0.45, allow_full_gap=True, realign=True,
        )
    except Exception:
        return [
            (f"{sp}.{meta[sp][0]}{meta[sp][1]}:{meta[sp][2]}-{meta[sp][3]}", core[sp])
            for sp in all_sps
        ], {"kept_core_only": 1, "len": len(core[all_sps[0]])}

    f_ok = [sp for sp in flank_sps if sp in left_aln and sp in right_aln]
    if len(f_ok) < 4:
        return [
            (f"{sp}.{meta[sp][0]}{meta[sp][1]}:{meta[sp][2]}-{meta[sp][3]}", core[sp])
            for sp in all_sps
        ], {"kept_core_only": 1, "len": len(core[all_sps[0]])}
    ll = len(left_aln[f_ok[0]])
    rl = len(right_aln[f_ok[0]])
    f_ok = [sp for sp in f_ok if len(left_aln[sp]) == ll and len(right_aln[sp]) == rl]
    if len(f_ok) < 4:
        return [
            (f"{sp}.{meta[sp][0]}{meta[sp][1]}:{meta[sp][2]}-{meta[sp][3]}", core[sp])
            for sp in all_sps
        ], {"kept_core_only": 1, "len": len(core[all_sps[0]])}
    left_aln = _drop_all_gap_cols({sp: left_aln[sp] for sp in f_ok})
    right_aln = _drop_all_gap_cols({sp: right_aln[sp] for sp in f_ok})

    ll = len(left_aln[f_ok[0]])
    rl = len(right_aln[f_ok[0]])
    ext_len = len(left_raw[f_ok[0]])
    # Guard against runaway flank stretch: drop stretched flank side rather than polluting block
    if max_flank_ratio > 0.0 and ll > ext_len * max_flank_ratio:
        left_aln = {sp: "" for sp in f_ok}
        trim_l = {sp: ext_len for sp in f_ok}
        ll = 0
    if max_flank_ratio > 0.0 and rl > ext_len * max_flank_ratio:
        right_aln = {sp: "" for sp in f_ok}
        trim_r = {sp: ext_len for sp in f_ok}
        rl = 0

    f_set = set(f_ok)
    gap_l = "-" * ll
    gap_r = "-" * rl
    out = []
    for sp in all_sps:
        chrom, strand, lo, hi = meta[sp]
        if sp in f_set:
            add_l = ext_len - trim_l[sp]
            add_r = ext_len - trim_r[sp]
            if strand == "+":
                lo_adj, hi_adj = lo - add_l, hi + add_r
            else:
                lo_adj, hi_adj = lo - add_r, hi + add_l
            seq_full = left_aln[sp] + core[sp] + right_aln[sp]
        else:
            lo_adj, hi_adj = lo, hi
            seq_full = gap_l + core[sp] + gap_r
        out.append((f"{sp}.{chrom}{strand}:{lo_adj}-{hi_adj}", seq_full))
    return out, {"expanded": 1, "len": len(out[0][1]), "ll": ll, "rl": rl}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--elements", type=Path, required=True, help="input clean CNE elements.fas")
    ap.add_argument("--genome-dir", type=Path, required=True, help="dir with <Species>.fa.gz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extend", type=int, default=160)
    ap.add_argument("--anchor-bp", type=int, default=9)
    ap.add_argument("--flank-trim-thr", type=float, default=0.45)
    ap.add_argument("--protect-proximal", type=int, default=14)
    ap.add_argument("--max-flank-ratio", type=float, default=2.2)
    ap.add_argument("--aligner", choices=("disttbfast", "mafft", "famsa"), default="disttbfast")
    ap.add_argument("--disttbfast-bin", default="disttbfast")
    ap.add_argument("--mafft-bin", default="mafft")
    ap.add_argument("--mafft-retree", type=int, default=1)
    ap.add_argument("--famsa-bin", default="famsa")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    t0 = time.time()
    blocks: list[tuple[dict[str, str], dict[str, tuple]]] = []
    by_sp: dict[str, list[tuple[int, str, str, int, int, str]]] = defaultdict(list)

    rows: dict[str, str] = {}
    meta: dict[str, tuple] = {}
    name = None
    chunks: list[str] = []

    def commit() -> None:
        if not rows:
            return
        bid = len(blocks)
        blocks.append((dict(rows), dict(meta)))
        for sp, seq in rows.items():
            chrom, strand, lo, hi = meta[sp]
            by_sp[sp].append((bid, chrom, strand, lo, hi, seq.replace("-", "").upper()))

    with args.elements.open() as fh:
        for line in fh:
            if line.startswith("###"):
                if name is not None:
                    rows[name] = "".join(chunks).upper()
                    name, chunks = None, []
                commit()
                if args.limit and len(blocks) >= args.limit:
                    break
                rows, meta = {}, {}
                continue
            if line.startswith(">"):
                if name is not None:
                    rows[name] = "".join(chunks).upper()
                hdr = split_header(line[1:].strip())
                name = hdr[0]
                meta[name] = (hdr[1], hdr[2], hdr[3], hdr[4])
                chunks = []
            else:
                chunks.append(line.strip())
    if (not args.limit or len(blocks) < args.limit) and (name is not None or rows):
        if name is not None:
            rows[name] = "".join(chunks).upper()
        commit()

    print(f"loaded {len(blocks):,} CNE blocks across {len(by_sp)} species ({time.time()-t0:.1f}s)", flush=True)

    payloads = []
    for sp, reqs in by_sp.items():
        gp = args.genome_dir / f"{sp}.fa.gz"
        if not gp.exists():
            gp = args.genome_dir / f"{sp}.fa"
        if gp.exists():
            payloads.append((sp, gp, reqs, args.extend))

    flanks_by_sp: dict[str, dict[int, tuple[str, str]]] = {}
    tot_match = tot_unmatch = 0
    with ProcessPoolExecutor(max_workers=min(len(payloads), args.workers)) as pool:
        for sp, out_d, m, u in pool.map(_extract_cne_flanks_for_species, payloads):
            flanks_by_sp[sp] = out_d
            tot_match += m
            tot_unmatch += u
    by_sp = defaultdict(list)
    gc.collect()
    print(
        f"verified & extracted flanks: matched={tot_match:,}, unmatched={tot_unmatch:,} "
        f"({100*tot_match/max(1,tot_match+tot_unmatch):.2f}%, {time.time()-t0:.1f}s)",
        flush=True,
    )

    aln_work = Path(f"/dev/shm/gpn_cne_ext_{os.getpid()}") if Path("/dev/shm").is_dir() else args.out.parent / "tmp_ext"
    aln_work.mkdir(parents=True, exist_ok=True)
    aligner_bin = (
        args.disttbfast_bin if args.aligner == "disttbfast"
        else (args.mafft_bin if args.aligner == "mafft" else args.famsa_bin)
    )

    tasks = []
    for bid, (core, m) in enumerate(blocks):
        lraw, rraw = {}, {}
        for sp in core:
            pair = flanks_by_sp.get(sp, {}).pop(bid, None)
            if pair is not None:
                lraw[sp], rraw[sp] = pair
        tasks.append((
            core, m, lraw, rraw, aln_work, args.aligner, aligner_bin,
            args.mafft_retree, args.anchor_bp, args.flank_trim_thr,
            args.protect_proximal, args.max_flank_ratio,
        ))
    blocks = []
    flanks_by_sp = {}
    gc.collect()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    n_exp = n_core_only = 0
    lens, lls, rls = [], [], []
    with args.out.open("w") as fout, ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        for idx, (out_blk, info) in enumerate(pool.map(_expand_one, tasks, chunksize=32), 1):
            if out_blk is not None:
                fout.write("###\n")
                for h, s in out_blk:
                    fout.write(f">{h}\n{s}\n")
                lens.append(info["len"])
                if info.get("expanded"):
                    n_exp += 1
                    lls.append(info["ll"])
                    rls.append(info["rl"])
                else:
                    n_core_only += 1
            if idx % 20000 == 0:
                print(f"  expanded {idx:,}/{len(tasks):,} ({time.time()-t0:.1f}s)", flush=True)

    qa = {
        "blocks_in": len(tasks),
        "expanded": n_exp,
        "kept_core_only": n_core_only,
        "coord_matched_rows": tot_match,
        "coord_unmatched_rows": tot_unmatch,
        "extend_bp": args.extend,
        "len_med": round(float(np.median(lens)), 1) if lens else 0.0,
        "len_p90": round(float(np.percentile(lens, 90)), 1) if lens else 0.0,
        "left_flank_med": round(float(np.median(lls)), 1) if lls else 0.0,
        "right_flank_med": round(float(np.median(rls)), 1) if rls else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (args.out.parent / "cne_expand_qa.json").write_text(json.dumps(qa, indent=2) + "\n")
    print(json.dumps(qa, indent=2), flush=True)
    if str(aln_work).startswith("/dev/shm/gpn_cne_ext_"):
        shutil.rmtree(aln_work, ignore_errors=True)


if __name__ == "__main__":
    main()

"""Build CDS-anchored regulatory element MSAs (ATG/5'UTR, STOP/3'UTR, gated TSS).

100% safe when some or all species lack UTR annotations in their GFFs:

1. **ATG_5p** (CDS-anchored, ZERO UTR annotation required):
   Uses the conserved start-codon column of ``elements_exon.fas`` + first CDS
   exon coordinates from GFF to extract ``[-up_atg, -1]`` upstream genomic DNA
   plus the codon-aligned first ``core_bp`` of CDS1. Works for 100% of species,
   including bare-CDS GFFs (e.g. Dugong, Shinisaurus, sharks, Drosophila).

2. **STOP_3p** (CDS-anchored, ZERO UTR annotation required):
   Uses the conserved stop-codon column of ``elements_exon.fas`` + last CDS
   exon coordinates to extract the codon-aligned last ``core_bp`` of terminal
   CDS plus ``[+1, +down_stop]`` downstream 3'UTR genomic DNA. Works for 100%
   of species regardless of GFF UTR completeness.

3. **TSS_prom** (strictly gated distal TSS promoter, NEVER assumes UTR exists):
   Includes a species ONLY when its GFF ``mRNA`` has a verified 5'UTR span
   ``>= min_utr5_span`` (default 256 bp, automatically excluding all bare-CDS
   species and avoiding overlap with ``ATG_5p``). Applies 11-mer homology
   clustering BEFORE alignment so alternative-promoter outliers are dropped
   instead of polluting the MSA.

All DNA flanks are aligned with ``disttbfast`` (or ``mafft``) with consensus
anchor pinning, symmetric leave-one-out 21-bp consensus outer-tail trimming
(divergent outer tails become clean ``-`` gaps with exact coordinate updates),
low-complexity filtering, and MSA-stretch gating (``msa_len / med_len <= 2.2``).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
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
    extract_flanks,
    revcomp,
    split_header,
)
from cnex_to_elements import filter_homolog_cluster, is_low_complexity


def _first_last_nongap(seq: str) -> tuple[int, int, int]:
    """Return ``(first_col, last_col, n_nongap)`` for an aligned row."""
    first = -1
    last = -1
    cnt = 0
    for i, ch in enumerate(seq):
        if ch != "-":
            if first == -1:
                first = i
            last = i
            cnt += 1
    return first, last, cnt


def _slice_core_cols(
    rows: dict[str, str],
    col_anchor: int,
    side: str,
    target_bp: int,
) -> tuple[int, int]:
    """Find alignment column slice ``[c0, c1)`` spanning ``target_bp`` majority bases."""
    sps = list(rows.keys())
    L = len(rows[sps[0]])
    n_sp = len(sps)
    min_obs = max(2, n_sp // 4)
    seen = 0
    if side == "left":
        c0 = col_anchor
        c1 = col_anchor
        for c in range(col_anchor, L):
            obs = sum(1 for sp in sps if rows[sp][c] != "-")
            c1 = c + 1
            if obs >= min_obs:
                seen += 1
                if seen >= target_bp:
                    break
        return c0, c1
    else:
        c1 = col_anchor + 1
        c0 = c1
        for c in range(col_anchor, -1, -1):
            obs = sum(1 for sp in sps if rows[sp][c] != "-")
            c0 = c
            if obs >= min_obs:
                seen += 1
                if seen >= target_bp:
                    break
        return c0, c1


def _build_atg_task(task) -> tuple[list[tuple[str, str]] | None, dict]:
    (
        core,
        up_raw,
        meta,
        aln_work,
        aligner,
        aligner_bin,
        mafft_retree,
        anchor_bp,
        flank_trim_thr,
        protect_proximal,
        max_len_ratio,
        min_4mer_ratio,
        min_species,
    ) = task
    sps = [sp for sp in core if sp in up_raw and not is_low_complexity(up_raw[sp], min_4mer_ratio)]
    if len(sps) < min_species:
        return None, {"dropped_lc": 1}
    core_sub = _drop_all_gap_cols({sp: core[sp] for sp in sps})
    anchor = _core_consensus_edge(core_sub, "left", anchor_bp) if anchor_bp > 0 else ""
    try:
        up_aln, trim_l = clean_and_realign_flank(
            {sp: up_raw[sp] for sp in sps}, anchor, "left", aln_work,
            aligner, aligner_bin, mafft_retree, flank_trim_thr, protect_proximal,
            min_run=8, row_min_agree=0.45, allow_full_gap=True, realign=True,
        )
    except Exception:
        return None, {"dropped_align": 1}

    sps_ok = [sp for sp in sps if sp in up_aln]
    if len(sps_ok) < min_species:
        return None, {"dropped_align": 1}
    ul = len(up_aln[sps_ok[0]])
    sps_ok = [sp for sp in sps_ok if len(up_aln[sp]) == ul]
    if len(sps_ok) < min_species:
        return None, {"dropped_align": 1}
    up_aln = _drop_all_gap_cols({sp: up_aln[sp] for sp in sps_ok})

    kept_lens = [len(up_raw[sp]) - trim_l[sp] for sp in sps_ok if len(up_raw[sp]) - trim_l[sp] >= 24]
    if len(kept_lens) < min_species:
        return None, {"dropped_short": 1}
    med_raw = float(np.median(kept_lens))
    up_len = len(up_aln[sps_ok[0]]) if sps_ok else 0
    if max_len_ratio > 0.0 and up_len > max(med_raw * max_len_ratio, med_raw + 120):
        return None, {"dropped_stretch": 1}

    core_sub = _drop_all_gap_cols({sp: core_sub[sp] for sp in sps_ok})
    out_blocks = []
    for sp in sps_ok:
        chrom, strand, lo, hi = meta[sp]
        tl = trim_l[sp]
        lo_adj, hi_adj = (lo + tl, hi) if strand == "+" else (lo, hi - tl)
        out_blocks.append((f"{sp}.{chrom}{strand}:{lo_adj}-{hi_adj}", up_aln[sp] + core_sub[sp]))
    tot_l = len(out_blocks[0][1])
    out_blocks = [(h, s) for h, s in out_blocks if len(s) == tot_l]
    if len(out_blocks) < min_species:
        return None, {"dropped_align": 1}
    return out_blocks, {
        "written": 1,
        "len": tot_l,
        "up_len": up_len,
        "med_raw": med_raw,
        "n_sp": len(out_blocks),
    }


def _build_stop_task(task) -> tuple[list[tuple[str, str]] | None, dict]:
    (
        core,
        dn_raw,
        meta,
        aln_work,
        aligner,
        aligner_bin,
        mafft_retree,
        anchor_bp,
        flank_trim_thr,
        protect_proximal,
        max_len_ratio,
        min_4mer_ratio,
        min_species,
    ) = task
    sps = [sp for sp in core if sp in dn_raw and not is_low_complexity(dn_raw[sp], min_4mer_ratio)]
    if len(sps) < min_species:
        return None, {"dropped_lc": 1}
    core_sub = _drop_all_gap_cols({sp: core[sp] for sp in sps})
    anchor = _core_consensus_edge(core_sub, "right", anchor_bp) if anchor_bp > 0 else ""
    try:
        dn_aln, trim_r = clean_and_realign_flank(
            {sp: dn_raw[sp] for sp in sps}, anchor, "right", aln_work,
            aligner, aligner_bin, mafft_retree, flank_trim_thr, protect_proximal,
            min_run=8, row_min_agree=0.45, allow_full_gap=True, realign=True,
        )
    except Exception:
        return None, {"dropped_align": 1}

    sps_ok = [sp for sp in sps if sp in dn_aln]
    if len(sps_ok) < min_species:
        return None, {"dropped_align": 1}
    dl = len(dn_aln[sps_ok[0]])
    sps_ok = [sp for sp in sps_ok if len(dn_aln[sp]) == dl]
    if len(sps_ok) < min_species:
        return None, {"dropped_align": 1}
    dn_aln = _drop_all_gap_cols({sp: dn_aln[sp] for sp in sps_ok})

    kept_lens = [len(dn_raw[sp]) - trim_r[sp] for sp in sps_ok if len(dn_raw[sp]) - trim_r[sp] >= 24]
    if len(kept_lens) < min_species:
        return None, {"dropped_short": 1}
    med_raw = float(np.median(kept_lens))
    dn_len = len(dn_aln[sps_ok[0]]) if sps_ok else 0
    if max_len_ratio > 0.0 and dn_len > max(med_raw * max_len_ratio, med_raw + 120):
        return None, {"dropped_stretch": 1}

    core_sub = _drop_all_gap_cols({sp: core_sub[sp] for sp in sps_ok})
    out_blocks = []
    for sp in sps_ok:
        chrom, strand, lo, hi = meta[sp]
        tr = trim_r[sp]
        lo_adj, hi_adj = (lo, hi - tr) if strand == "+" else (lo + tr, hi)
        out_blocks.append((f"{sp}.{chrom}{strand}:{lo_adj}-{hi_adj}", core_sub[sp] + dn_aln[sp]))
    tot_l = len(out_blocks[0][1])
    out_blocks = [(h, s) for h, s in out_blocks if len(s) == tot_l]
    if len(out_blocks) < min_species:
        return None, {"dropped_align": 1}
    return out_blocks, {
        "written": 1,
        "len": tot_l,
        "dn_len": dn_len,
        "med_raw": med_raw,
        "n_sp": len(out_blocks),
    }


def _build_tss_task(task) -> tuple[list[tuple[str, str]] | None, dict]:
    (
        seqs_raw,
        meta,
        aln_work,
        aligner,
        aligner_bin,
        mafft_retree,
        flank_trim_thr,
        protect_proximal,
        max_len_ratio,
        min_4mer_ratio,
        homolog_k,
        homolog_min_shared,
        min_tss_species,
    ) = task
    items = [(sp, s) for sp, s in seqs_raw.items() if not is_low_complexity(s, min_4mer_ratio)]
    if len(items) < min_tss_species:
        return None, {"dropped_lc": 1}
    n_before = len(items)
    if homolog_min_shared > 0:
        items = filter_homolog_cluster(items, k=homolog_k, min_shared=homolog_min_shared)
    n_clust_drop = n_before - len(items)
    if len(items) < min_tss_species:
        return None, {"dropped_cluster": 1, "clust_drop_rows": n_clust_drop}

    try:
        aln = align_dna(items, aln_work, aligner, aligner_bin, mafft_retree)
    except Exception:
        return None, {"dropped_align": 1, "clust_drop_rows": n_clust_drop}

    sps_ok = [sp for sp, _ in items if sp in aln]
    if len(sps_ok) < min_tss_species:
        return None, {"dropped_align": 1, "clust_drop_rows": n_clust_drop}
    L = len(aln[sps_ok[0]])
    sps_ok = [sp for sp in sps_ok if len(aln[sp]) == L]
    if len(sps_ok) < min_tss_species:
        return None, {"dropped_align": 1, "clust_drop_rows": n_clust_drop}
    aln = {sp: aln[sp] for sp in sps_ok}

    if flank_trim_thr > 0.0:
        aln, trim_l = _trim_flank_row_counts(
            aln, "left", flank_trim_thr, protect_proximal=protect_proximal,
            min_run=8, row_min_agree=0.45, allow_full_gap=True,
        )
        aln, trim_r = _trim_flank_row_counts(
            aln, "right", flank_trim_thr, protect_proximal=protect_proximal,
            min_run=8, row_min_agree=0.45, allow_full_gap=True,
        )
    else:
        trim_l = {sp: 0 for sp in sps_ok}
        trim_r = {sp: 0 for sp in sps_ok}
    aln = _drop_all_gap_cols(aln)

    # Keep only rows that still retain >= 64 aligned bases after outer trimming, then compact-realign.
    raw_map = dict(items)
    trimmed_items = []
    kept_sps = []
    for sp in sps_ok:
        tl, tr = trim_l[sp], trim_r[sp]
        raw_s = raw_map[sp]
        sub = raw_s[tl : max(tl, len(raw_s) - tr)]
        if len(sub) >= 64:
            kept_sps.append(sp)
            trimmed_items.append((sp, sub))
    if len(kept_sps) < min_tss_species:
        return None, {"dropped_short": 1, "clust_drop_rows": n_clust_drop}
    try:
        aln2 = align_dna(trimmed_items, aln_work, aligner, aligner_bin, mafft_retree)
        if all(sp in aln2 for sp in kept_sps):
            L2 = len(aln2[kept_sps[0]])
            if all(len(aln2[sp]) == L2 for sp in kept_sps):
                aln = _drop_all_gap_cols({sp: aln2[sp] for sp in kept_sps})
            else:
                aln = _drop_all_gap_cols({sp: aln[sp] for sp in kept_sps})
        else:
            aln = _drop_all_gap_cols({sp: aln[sp] for sp in kept_sps})
    except Exception:
        aln = _drop_all_gap_cols({sp: aln[sp] for sp in kept_sps})
    tot_l = len(aln[kept_sps[0]])
    med_raw = float(np.median([sum(1 for c in aln[sp] if c != "-") for sp in kept_sps]))
    if max_len_ratio > 0.0 and tot_l > max(med_raw * max_len_ratio, med_raw + 120):
        return None, {"dropped_stretch": 1, "clust_drop_rows": n_clust_drop}

    out_blocks = []
    for sp in kept_sps:
        chrom, strand, lo, hi = meta[sp]
        tl, tr = trim_l[sp], trim_r[sp]
        if strand == "+":
            lo_adj, hi_adj = lo + tl, hi - tr
        else:
            lo_adj, hi_adj = lo + tr, hi - tl
        out_blocks.append((f"{sp}.{chrom}{strand}:{lo_adj}-{hi_adj}", aln[sp]))
    return out_blocks, {
        "written": 1,
        "len": tot_l,
        "med_raw": med_raw,
        "n_sp": len(out_blocks),
        "clust_drop_rows": n_clust_drop,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True, help="work/<CLADE>/data dir containing Gff/ and rawGenomes/")
    ap.add_argument("--elements", type=Path, required=True, help="codon-aligned elements_exon.fas")
    ap.add_argument("--species", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out-prom", type=Path, required=True, help="output FASTA for ATG_5p + gated TSS_prom")
    ap.add_argument("--out-utr3", type=Path, required=True, help="output FASTA for STOP_3p (3'UTR)")
    ap.add_argument("--up-atg", type=int, default=256, help="bp upstream of first CDS start codon (ATG_5p)")
    ap.add_argument("--down-stop", type=int, default=320, help="bp downstream of last CDS stop codon (STOP_3p)")
    ap.add_argument("--core-bp", type=int, default=64, help="codon-aligned CDS anchor bp kept inside ATG_5p and STOP_3p")
    ap.add_argument("--tss-up", type=int, default=256, help="bp upstream of verified TSS (mRNA 5'-end)")
    ap.add_argument("--tss-down", type=int, default=96, help="bp downstream of verified TSS")
    ap.add_argument("--min-utr5-span", type=int, default=256,
                    help="minimum |mRNA_5' - CDS1_5'| required to trust a species' TSS (excludes bare-CDS GFFs and avoids ATG overlap)")
    ap.add_argument("--min-species", type=int, default=8, help="minimum species per ATG_5p / STOP_3p block")
    ap.add_argument("--min-tss-species", type=int, default=8, help="minimum verified-5'UTR homologous species per TSS_prom block")
    ap.add_argument("--anchor-bp", type=int, default=12)
    ap.add_argument("--flank-trim-thr", type=float, default=0.45)
    ap.add_argument("--protect-proximal", type=int, default=24)
    ap.add_argument("--max-len-ratio", type=float, default=2.2)
    ap.add_argument("--min-4mer-ratio", type=float, default=0.25)
    ap.add_argument("--homolog-k", type=int, default=11)
    ap.add_argument("--homolog-min-shared", type=int, default=3)
    ap.add_argument("--aligner", choices=("disttbfast", "mafft", "famsa"), default="disttbfast")
    ap.add_argument("--disttbfast-bin", default="disttbfast")
    ap.add_argument("--mafft-bin", default="mafft")
    ap.add_argument("--mafft-retree", type=int, default=1)
    ap.add_argument("--famsa-bin", default="famsa")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="optional cap on gene blocks for fast pilot QA")
    args = ap.parse_args()

    t0 = time.time()
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    genes_cache = work / "genes.pkl"
    if genes_cache.exists():
        genes = pickle.loads(genes_cache.read_bytes())
        print(f"loaded cached genes.pkl ({len(genes)} species)", flush=True)
    else:
        from build_exon_elements import parse_gff
        species_list = [l.strip() for l in args.species.read_text().splitlines() if l.strip()]
        gff_dir = args.data / "Gff"
        genes = {}
        for sp in species_list:
            gp = gff_dir / f"{sp}.gff"
            if gp.exists():
                genes[sp] = parse_gff(gp)
        genes_cache.write_bytes(pickle.dumps(genes))
        print(f"parsed & cached {len(genes)} species GFFs ({time.time()-t0:.1f}s)", flush=True)

    # Map (chrom, cds_min, cds_max) -> transcript id per species
    index: dict[str, dict[tuple[str, int, int], str]] = {sp: {} for sp in genes}
    for sp, table in genes.items():
        for ident, entry in table.items():
            key = (
                entry["chrom"],
                min(s for s, _, _ in entry["segs"]),
                max(e for _, e, _ in entry["segs"]),
            )
            index[sp].setdefault(key, ident)

    atg_plans = []
    stop_plans = []
    tss_plans = []
    requests: dict[str, list[tuple[str, str, int, int]]] = defaultdict(list)
    n_blocks = 0

    def plan_block(block_id: int, rows: dict[str, str], hdrs: dict[str, tuple]) -> None:
        matched: dict[str, tuple[str, dict, str, str, int, int, int]] = {}
        for sp, seq in rows.items():
            h = hdrs.get(sp)
            if h is None:
                continue
            _, chrom, strand, s0, e0 = h
            ident = index.get(sp, {}).get((chrom, s0, e0))
            if ident is None:
                continue
            entry = genes[sp][ident]
            fc, lc, ng = _first_last_nongap(seq)
            if ng < 30:
                continue
            matched[sp] = (seq, entry, chrom, strand, fc, lc, ng)
        if len(matched) < args.min_species:
            return

        # ---- 1. ATG_5p: mode of first non-gap column (exact conserved start codon) ----
        fc_counts = Counter(v[4] for v in matched.values())
        col_atg, _ = fc_counts.most_common(1)[0]
        atg_sps = [sp for sp, v in matched.items() if v[4] == col_atg]
        if len(atg_sps) >= args.min_species:
            c0, c1 = _slice_core_cols({sp: matched[sp][0] for sp in atg_sps}, col_atg, "left", args.core_bp)
            core_atg, meta_atg = {}, {}
            for sp in atg_sps:
                seq, entry, chrom, strand, _, _, _ = matched[sp]
                cseq = seq[c0:c1]
                c_ng = sum(1 for ch in cseq if ch != "-")
                gs1, ge1, _ = entry["segs"][0]
                if c_ng < 15 or (ge1 - gs1 + 1) < c_ng:
                    continue
                if strand == "+":
                    u_lo, u_hi = gs1 - args.up_atg, gs1 - 1
                    span_lo, span_hi = u_lo, gs1 + c_ng - 1
                else:
                    u_lo, u_hi = ge1 + 1, ge1 + args.up_atg
                    span_lo, span_hi = ge1 - c_ng + 1, u_hi
                if u_lo < 1 or span_lo < 1:
                    continue
                key = f"A|{block_id}|{sp}"
                requests[sp].append((key, chrom, u_lo, u_hi))
                core_atg[sp] = cseq
                meta_atg[sp] = (chrom, strand, span_lo, span_hi)
            if len(core_atg) >= args.min_species:
                atg_plans.append((block_id, core_atg, meta_atg))

        # ---- 2. STOP_3p: mode of last non-gap column (exact conserved stop codon) ----
        lc_counts = Counter(v[5] for v in matched.values())
        col_stop, _ = lc_counts.most_common(1)[0]
        stop_sps = [sp for sp, v in matched.items() if v[5] == col_stop]
        if len(stop_sps) >= args.min_species:
            c0, c1 = _slice_core_cols({sp: matched[sp][0] for sp in stop_sps}, col_stop, "right", args.core_bp)
            core_stop, meta_stop = {}, {}
            for sp in stop_sps:
                seq, entry, chrom, strand, _, _, total_ng = matched[sp]
                cseq = seq[c0:c1]
                c_ng = sum(1 for ch in cseq if ch != "-")
                gsl, gel, _ = entry["segs"][-1]
                cds_tot = sum(e - s + 1 for s, e, _ in entry["segs"])
                rem = cds_tot - total_ng  # 3 if stop codon stripped by build_exon_elements.py, else 0
                if rem not in (0, 3) or c_ng < 15 or (gel - gsl + 1) < c_ng + rem:
                    continue
                if strand == "+":
                    end_core = gel - rem
                    d_lo, d_hi = end_core + 1, end_core + args.down_stop
                    span_lo, span_hi = end_core - c_ng + 1, d_hi
                else:
                    end_core = gsl + rem
                    d_lo, d_hi = end_core - args.down_stop, end_core - 1
                    span_lo, span_hi = d_lo, end_core + c_ng - 1
                if d_lo < 1 or span_lo < 1:
                    continue
                key = f"S|{block_id}|{sp}"
                requests[sp].append((key, chrom, d_lo, d_hi))
                core_stop[sp] = cseq
                meta_stop[sp] = (chrom, strand, span_lo, span_hi)
            if len(core_stop) >= args.min_species:
                stop_plans.append((block_id, core_stop, meta_stop))

        # ---- 3. TSS_prom: STRICTLY GATED on verified 5'UTR >= min_utr5_span ----
        meta_tss = {}
        for sp, (_, entry, chrom, strand, _, _, _) in matched.items():
            ms, me = entry["start"], entry["end"]
            gs1, ge1, _ = entry["segs"][0]
            if strand == "+":
                u5_span = gs1 - ms
                if u5_span < args.min_utr5_span:
                    continue
                t_lo, t_hi = ms - args.tss_up, ms + args.tss_down - 1
            else:
                u5_span = me - ge1
                if u5_span < args.min_utr5_span:
                    continue
                t_lo, t_hi = me - args.tss_down + 1, me + args.tss_up
            if t_lo < 1:
                continue
            key = f"T|{block_id}|{sp}"
            requests[sp].append((key, chrom, t_lo, t_hi))
            meta_tss[sp] = (chrom, strand, t_lo, t_hi)
        if len(meta_tss) >= args.min_tss_species:
            tss_plans.append((block_id, meta_tss))

    rows: dict[str, str] = {}
    hdrs: dict[str, tuple] = {}
    name = None
    chunks: list[str] = []
    stopped = False
    with args.elements.open() as fh:
        for line in fh:
            if line.startswith("###"):
                if name is not None:
                    rows[name] = "".join(chunks)
                    name, chunks = None, []
                if rows:
                    plan_block(n_blocks, rows, hdrs)
                    n_blocks += 1
                    if args.limit and n_blocks >= args.limit:
                        stopped = True
                        break
                rows, hdrs, name, chunks = {}, {}, None, []
                continue
            if line.startswith(">"):
                if name is not None:
                    rows[name] = "".join(chunks)
                hdr = split_header(line[1:].strip())
                name = hdr[0]
                hdrs[name] = hdr
                chunks = []
            else:
                chunks.append(line.strip())
    if not stopped:
        if name is not None:
            rows[name] = "".join(chunks)
        if rows:
            plan_block(n_blocks, rows, hdrs)
            n_blocks += 1

    print(
        f"planned from {n_blocks:,} genes: ATG_5p={len(atg_plans):,}, "
        f"STOP_3p={len(stop_plans):,}, TSS_prom={len(tss_plans):,} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # Single genome pass per species
    fetched: dict[str, dict[str, str]] = {}
    jobs = []
    for sp, reqs in requests.items():
        gp = args.data / "rawGenomes" / f"{sp}.fa.gz"
        if gp.exists() and reqs:
            jobs.append((sp, reqs, gp))
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
        futs = [(sp, pool.submit(extract_flanks, gp, reqs)) for sp, reqs, gp in jobs]
        for sp, fut in futs:
            fetched[sp] = fut.result()
    print(f"extracted genomic slices across {len(fetched)} species ({time.time()-t0:.1f}s)", flush=True)

    genes = {}
    index = {}
    requests = defaultdict(list)
    gc.collect()

    aln_work = Path(f"/dev/shm/gpn_reg_aln_{os.getpid()}") if Path("/dev/shm").is_dir() else work
    aln_work.mkdir(parents=True, exist_ok=True)
    aligner_bin = (
        args.disttbfast_bin if args.aligner == "disttbfast"
        else (args.mafft_bin if args.aligner == "mafft" else args.famsa_bin)
    )

    # Build task payloads while popping slices to keep RAM tight
    atg_tasks = []
    for bid, core_atg, meta_atg in atg_plans:
        up_raw, kept_core, kept_meta = {}, {}, {}
        for sp in core_atg:
            s = fetched.get(sp, {}).pop(f"A|{bid}|{sp}", None)
            if not s or len(s) != args.up_atg:
                continue
            if meta_atg[sp][1] == "-":
                s = revcomp(s)
            up_raw[sp], kept_core[sp], kept_meta[sp] = s, core_atg[sp], meta_atg[sp]
        if len(kept_core) >= args.min_species:
            atg_tasks.append((
                kept_core, up_raw, kept_meta, aln_work, args.aligner, aligner_bin,
                args.mafft_retree, args.anchor_bp, args.flank_trim_thr,
                args.protect_proximal, args.max_len_ratio, args.min_4mer_ratio,
                args.min_species,
            ))
    atg_plans = []

    stop_tasks = []
    for bid, core_stop, meta_stop in stop_plans:
        dn_raw, kept_core, kept_meta = {}, {}, {}
        for sp in core_stop:
            s = fetched.get(sp, {}).pop(f"S|{bid}|{sp}", None)
            if not s or len(s) != args.down_stop:
                continue
            if meta_stop[sp][1] == "-":
                s = revcomp(s)
            dn_raw[sp], kept_core[sp], kept_meta[sp] = s, core_stop[sp], meta_stop[sp]
        if len(kept_core) >= args.min_species:
            stop_tasks.append((
                kept_core, dn_raw, kept_meta, aln_work, args.aligner, aligner_bin,
                args.mafft_retree, args.anchor_bp, args.flank_trim_thr,
                args.protect_proximal, args.max_len_ratio, args.min_4mer_ratio,
                args.min_species,
            ))
    stop_plans = []

    tss_len_exp = args.tss_up + args.tss_down
    tss_tasks = []
    for bid, meta_tss in tss_plans:
        seqs_raw, kept_meta = {}, {}
        for sp in meta_tss:
            s = fetched.get(sp, {}).pop(f"T|{bid}|{sp}", None)
            if not s or len(s) != tss_len_exp:
                continue
            if meta_tss[sp][1] == "-":
                s = revcomp(s)
            seqs_raw[sp], kept_meta[sp] = s, meta_tss[sp]
        if len(seqs_raw) >= args.min_tss_species:
            tss_tasks.append((
                seqs_raw, kept_meta, aln_work, args.aligner, aligner_bin,
                args.mafft_retree, args.flank_trim_thr, max(args.protect_proximal, 32),
                args.max_len_ratio, args.min_4mer_ratio, args.homolog_k,
                args.homolog_min_shared, args.min_tss_species,
            ))
    tss_plans = []
    fetched = {}
    gc.collect()

    print(
        f"ready tasks: ATG_5p={len(atg_tasks):,}, STOP_3p={len(stop_tasks):,}, "
        f"TSS_prom={len(tss_tasks):,} (workers={args.workers})",
        flush=True,
    )

    args.out_prom.parent.mkdir(parents=True, exist_ok=True)
    args.out_utr3.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")

    def summarize(name_s: str, infos: list[dict]) -> dict:
        lens = [d["len"] for d in infos if "len" in d]
        sps = [d["n_sp"] for d in infos if "n_sp" in d]
        ratios = [
            (d.get("up_len", d.get("dn_len", d["len"])) / max(1.0, d["med_raw"]))
            for d in infos if "med_raw" in d
        ]
        rep = {
            "written": sum(d.get("written", 0) for d in infos),
            "dropped_lc": sum(d.get("dropped_lc", 0) for d in infos),
            "dropped_cluster": sum(d.get("dropped_cluster", 0) for d in infos),
            "dropped_align": sum(d.get("dropped_align", 0) for d in infos),
            "dropped_short": sum(d.get("dropped_short", 0) for d in infos),
            "dropped_stretch": sum(d.get("dropped_stretch", 0) for d in infos),
            "clust_drop_rows": sum(d.get("clust_drop_rows", 0) for d in infos),
        }
        if lens:
            rep["len_med"] = round(float(np.median(lens)), 1)
            rep["len_p90"] = round(float(np.percentile(lens, 90)), 1)
            rep["sp_med"] = round(float(np.median(sps)), 1)
            rep["msa_to_raw_med"] = round(float(np.median(ratios)), 3)
            rep["msa_to_raw_p90"] = round(float(np.percentile(ratios, 90)), 3)
        print(f"  [{name_s}] {json.dumps(rep)}", flush=True)
        return rep

    atg_infos, tss_infos, stop_infos = [], [], []
    with args.out_prom.open("w") as f_prom, args.out_utr3.open("w") as f_utr3:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            for blocks_out, info in pool.map(_build_atg_task, atg_tasks, chunksize=32):
                atg_infos.append(info)
                if blocks_out is not None:
                    f_prom.write("###\n")
                    for h, s in blocks_out:
                        f_prom.write(f">{h}\n{s}\n")
            for blocks_out, info in pool.map(_build_tss_task, tss_tasks, chunksize=32):
                tss_infos.append(info)
                if blocks_out is not None:
                    f_prom.write("###\n")
                    for h, s in blocks_out:
                        f_prom.write(f">{h}\n{s}\n")
            for blocks_out, info in pool.map(_build_stop_task, stop_tasks, chunksize=32):
                stop_infos.append(info)
                if blocks_out is not None:
                    f_utr3.write("###\n")
                    for h, s in blocks_out:
                        f_utr3.write(f">{h}\n{s}\n")

    qa = {
        "gene_blocks": n_blocks,
        "elapsed_sec": round(time.time() - t0, 2),
        "atg_5p": summarize("ATG_5p", atg_infos),
        "tss_prom": summarize("TSS_prom", tss_infos),
        "stop_3p": summarize("STOP_3p", stop_infos),
    }
    (work / "gene_reg_qa.json").write_text(json.dumps(qa, indent=2) + "\n")
    try:
        import shutil
        if str(aln_work).startswith("/dev/shm/gpn_reg_aln_"):
            shutil.rmtree(aln_work, ignore_errors=True)
    except Exception:
        pass
    print(f"DONE gene regulatory elements in {qa['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

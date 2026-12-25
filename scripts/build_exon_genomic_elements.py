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


# Exact flags traced from `mafft --nuc --retree 1 --maxiterate 0 --thread 1` (DNA200, 8.8x faster than shell wrapper).
DISTTBFAST_FLAGS = (
    "-q", "0", "-E", "1", "-V", "-1.53", "-s", "0.0", "-W", "6",
    "-O", "-C", "1-1", "-D", "-b", "62", "-g", "0",
    "-f", "-1.53", "-Q", "100.0", "-h", "0", "-F", "-X", "0.1", "-x", "100",
)


def align_dna(
    rows: list[tuple[str, str]],
    work: Path,
    aligner: str = "disttbfast",
    aligner_bin: str = "disttbfast",
    mafft_retree: int = 1,
) -> dict[str, str]:
    """Align short DNA intron flanks with direct ``disttbfast`` or ``mafft --nuc``."""
    pid = os.getpid()
    tmpdir = work / f"flank_w{pid}"
    tmpdir.mkdir(parents=True, exist_ok=True)
    src = tmpdir / "in.fa"
    src.write_text("".join(f">{k}\n{v}\n" for k, v in rows))
    if aligner == "disttbfast":
        proc = subprocess.run(
            [aligner_bin, *DISTTBFAST_FLAGS, "-i", str(src)],
            cwd=str(tmpdir),
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-400:])
        text = proc.stdout
    elif aligner == "mafft":
        env = dict(os.environ, TMPDIR=str(tmpdir))
        proc = subprocess.run(
            [aligner_bin, "--nuc", "--retree", str(mafft_retree), "--maxiterate", "0", "--quiet", "--thread", "1", str(src)],
            env=env, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-400:])
        text = proc.stdout
    else:
        dst = tmpdir / "out.fa"
        proc = subprocess.run([aligner_bin, "-t", "1", str(src), str(dst)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-400:])
        text = dst.read_text()
    out: dict[str, str] = {}
    name, chunks = None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if name is not None:
                out[name] = "".join(chunks).upper()
            name = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line.strip())
    if name is not None:
        out[name] = "".join(chunks).upper()
    return out


def _core_consensus_edge(core: dict[str, str], side: str, n_bp: int) -> str:
    """Return ``n_bp`` consensus exon-edge ACGT bases to anchor adjacent splice sites."""
    if n_bp <= 0 or not core:
        return ""
    sps = list(core.keys())
    L = len(core[sps[0]])
    if L == 0:
        return ""
    cols = range(L) if side == "left" else range(L - 1, -1, -1)
    bases = []
    for c in cols:
        cnt = {"A": 0, "C": 0, "G": 0, "T": 0}
        for sp in sps:
            ch = core[sp][c].upper()
            if ch in cnt:
                cnt[ch] += 1
        tot = sum(cnt.values())
        if tot == 0:
            continue
        bases.append(max(cnt, key=cnt.__getitem__))
        if len(bases) >= n_bp:
            break
    if side == "right":
        bases.reverse()
    return "".join(bases)


def _strip_anchor(aln: dict[str, str], anchor: str, side: str) -> dict[str, str]:
    """Strip pinned exon-edge anchor from aligned flanks losslessly."""
    k = len(anchor)
    if k == 0 or not aln:
        return aln
    sps = list(aln.keys())
    L = len(aln[sps[0]])
    if side == "left":
        # Fast exact path: all rows kept the identical anchor ungapped at the right end.
        if L >= k and all(aln[sp][-k:] == anchor for sp in sps):
            return {sp: aln[sp][:-k] for sp in sps}
        # Fallback: drop the last k non-gap bases from each row and trim trailing all-gap cols.
        stripped = {}
        for sp in sps:
            s = aln[sp]
            rem = k
            out = list(s)
            for idx in range(len(out) - 1, -1, -1):
                if out[idx] != "-":
                    out[idx] = "-"
                    rem -= 1
                    if rem == 0:
                        break
            stripped[sp] = "".join(out)
        return _drop_all_gap_cols(stripped)
    else:
        if L >= k and all(aln[sp][:k] == anchor for sp in sps):
            return {sp: aln[sp][k:] for sp in sps}
        stripped = {}
        for sp in sps:
            s = aln[sp]
            rem = k
            out = list(s)
            for idx in range(len(out)):
                if out[idx] != "-":
                    out[idx] = "-"
                    rem -= 1
                    if rem == 0:
                        break
            stripped[sp] = "".join(out)
        return _drop_all_gap_cols(stripped)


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


def _trim_flank_row_counts(
    aln: dict[str, str],
    side: str,
    thr: float,
    protect_proximal: int = 14,
    win: int = 21,
    min_run: int = 1,
    row_min_agree: float = 0.0,
    allow_full_gap: bool = False,
) -> tuple[dict[str, str], dict[str, int]]:
    """Trim outer low-agreement pseudo-alignment tails in a flank MSA.

    100% species-symmetric: compares each species against the leave-one-species-out
    majority consensus column in a sliding ``win``-bp window.  When ``min_run > 1``,
    walks inward until encountering ``min_run`` consecutive real bases with window
    agreement ``>= thr`` (prevents a single lucky coincidence from halting trimming).
    When ``row_min_agree > 0`` and the surviving bases still fall below
    ``row_min_agree`` LOO agreement, trims the row down to ``0`` (when
    ``allow_full_gap=True``) or ``protect_proximal``.
    """
    sps = list(aln.keys())
    if not sps or thr <= 0.0:
        return aln, {sp: 0 for sp in sps}
    L = len(aln[sps[0]])
    if L == 0 or not all(len(aln[sp]) == L for sp in sps):
        return aln, {sp: 0 for sp in sps}
    # Map bytes: A/C/G/T -> 0..3, else -> 4
    arr = np.full((len(sps), L), 4, dtype=np.uint8)
    for i, sp in enumerate(sps):
        raw = np.frombuffer(aln[sp].encode("ascii", "replace"), dtype=np.uint8) & 0xDF
        arr[i, raw == 65] = 0
        arr[i, raw == 67] = 1
        arr[i, raw == 71] = 2
        arr[i, raw == 84] = 3
    cnts = np.zeros((4, L), dtype=np.int32)
    for b in range(4):
        cnts[b] = (arr == b).sum(axis=0)
    tot = cnts.sum(axis=0)
    ker = np.ones(win, dtype=np.float32)
    out_aln: dict[str, str] = {}
    n_trim: dict[str, int] = {}
    run_req = max(1, int(min_run))
    for i, sp in enumerate(sps):
        row_s = aln[sp]
        row_a = arr[i]
        is_base = row_a < 4
        n_real = int(is_base.sum())
        if n_real <= protect_proximal and not allow_full_gap:
            out_aln[sp] = row_s
            n_trim[sp] = 0
            continue
        c_loo = cnts.copy()
        cols_b = np.flatnonzero(is_base)
        c_loo[row_a[cols_b], cols_b] -= 1
        tot_loo = tot - is_base.astype(np.int32)
        valid_col = tot_loo >= 3
        cons = np.argmax(c_loo, axis=0)
        eq = ((row_a == cons) & is_base & valid_col).astype(np.float32)
        va = (is_base & valid_col).astype(np.float32)
        eq_s = np.convolve(eq, ker, mode="same")
        va_s = np.convolve(va, ker, mode="same")
        agree = np.where(va_s >= 3.0, eq_s / np.maximum(1.0, va_s), 1.0)

        # Ordered indices of real-base columns from outer edge inward
        base_cols = cols_b if side == "left" else cols_b[::-1]
        max_trim = max(0, n_real - protect_proximal)
        # Find first sustained homologous run of length run_req with agree >= thr
        cut_k = max_trim
        consec = 0
        for k in range(max_trim + run_req):
            if k >= n_real:
                break
            if agree[base_cols[k]] >= thr:
                consec += 1
                if consec >= run_req:
                    cut_k = min(max_trim, k - run_req + 1)
                    break
            else:
                consec = 0
        # Check residual agreement on surviving bases; gap out completely diverged rows
        if row_min_agree > 0.0:
            rem_cols = base_cols[cut_k:]
            rem_va = float(va[rem_cols].sum())
            if rem_va >= 12.0 and (float(eq[rem_cols].sum()) / rem_va) < row_min_agree:
                cut_k = n_real if allow_full_gap else max_trim

        chars = list(row_s)
        for k in range(cut_k):
            chars[int(base_cols[k])] = "-"
        out_aln[sp] = "".join(chars)
        n_trim[sp] = int(cut_k)
    return out_aln, n_trim


def clean_and_realign_flank(
    raw_seqs: dict[str, str],
    anchor: str,
    side: str,
    aln_work: Path,
    aligner: str,
    aligner_bin: str,
    mafft_retree: int,
    flank_trim_thr: float,
    protect_proximal: int,
    *,
    min_run: int = 8,
    row_min_agree: float = 0.45,
    allow_full_gap: bool = False,
    realign: bool = True,
) -> tuple[dict[str, str], dict[str, int]]:
    """Two-pass flank alignment: Pass-1 align -> LOO tail/row trim -> Pass-2 compact realign."""
    sps = list(raw_seqs.keys())
    if not sps:
        return {}, {}
    vals = [raw_seqs[sp] for sp in sps]
    if len(set(vals)) == 1:
        return {sp: raw_seqs[sp] for sp in sps}, {sp: 0 for sp in sps}

    def _run_aln(seqs_d: dict[str, str]) -> dict[str, str]:
        ks = list(seqs_d.keys())
        if len(ks) == 1:
            return dict(seqs_d)
        if side == "left":
            rows_in = [(sp, seqs_d[sp] + anchor) for sp in ks]
        else:
            rows_in = [(sp, anchor + seqs_d[sp]) for sp in ks]
        out = align_dna(rows_in, aln_work, aligner, aligner_bin, mafft_retree)
        if anchor:
            out = _strip_anchor(out, anchor, side)
        return out

    aln1 = _run_aln(raw_seqs)
    sps_ok = [sp for sp in sps if sp in aln1]
    if not sps_ok:
        return {}, {}
    L1 = len(aln1[sps_ok[0]])
    sps_ok = [sp for sp in sps_ok if len(aln1[sp]) == L1]
    aln1 = {sp: aln1[sp] for sp in sps_ok}

    if flank_trim_thr <= 0.0:
        return _drop_all_gap_cols(aln1), {sp: 0 for sp in sps_ok}

    aln1_t, trim_n = _trim_flank_row_counts(
        aln1, side, flank_trim_thr,
        protect_proximal=protect_proximal,
        min_run=min_run,
        row_min_agree=row_min_agree,
        allow_full_gap=allow_full_gap,
    )
    if not realign or not any(v > 0 for v in trim_n.values()):
        return _drop_all_gap_cols(aln1_t), trim_n

    # Slice exact untrimmed substrings and re-align so divergent insertions vanish.
    kept_raw: dict[str, str] = {}
    for sp in sps_ok:
        t = trim_n[sp]
        s = raw_seqs[sp]
        sub = (s[t:] if side == "left" else s[: max(0, len(s) - t)])
        if sub:
            kept_raw[sp] = sub
    if len(kept_raw) < 2:
        return _drop_all_gap_cols(aln1_t), trim_n

    try:
        aln2 = _run_aln(kept_raw)
        k_ok = [sp for sp in kept_raw if sp in aln2]
        if len(k_ok) != len(kept_raw):
            return _drop_all_gap_cols(aln1_t), trim_n
        L2 = len(aln2[k_ok[0]])
        if any(len(aln2[sp]) != L2 for sp in k_ok):
            return _drop_all_gap_cols(aln1_t), trim_n
        aln2 = _drop_all_gap_cols(aln2)
        L2 = len(aln2[k_ok[0]])
        gap_row = "-" * L2
        final = {sp: (aln2[sp] if sp in aln2 else gap_row) for sp in sps_ok}
        return final, trim_n
    except Exception:
        return _drop_all_gap_cols(aln1_t), trim_n


def _drop_all_gap_cols(seqs: dict[str, str]) -> dict[str, str]:
    sps = list(seqs.keys())
    if not sps:
        return seqs
    L = len(seqs[sps[0]])
    if L == 0:
        return seqs
    arr = np.frombuffer("".join(seqs[sp] for sp in sps).encode("ascii"), dtype=np.uint8).reshape(len(sps), L)
    keep = (arr != 45).any(axis=0)  # b'-'
    if keep.all():
        return seqs
    idx = np.flatnonzero(keep)
    return {sp: arr[i, idx].tobytes().decode("ascii") for i, sp in enumerate(sps)}


def _filter_core_outliers(
    core: dict[str, str],
    min_ident: float,
    min_cov: float,
) -> dict[str, str]:
    """Drop species whose codon-aligned exon core disagrees with block consensus."""
    if len(core) < 4 or (min_ident <= 0.0 and min_cov <= 0.0):
        return core
    sps = list(core.keys())
    L = len(core[sps[0]])
    if L == 0 or not all(len(core[sp]) == L for sp in sps):
        return {}
    arr = np.full((len(sps), L), 4, dtype=np.uint8)
    for i, sp in enumerate(sps):
        raw = np.frombuffer(core[sp].encode("ascii", "replace"), dtype=np.uint8) & 0xDF
        arr[i, raw == 65] = 0
        arr[i, raw == 67] = 1
        arr[i, raw == 71] = 2
        arr[i, raw == 84] = 3
    cnts = np.zeros((4, L), dtype=np.int32)
    for b in range(4):
        cnts[b] = (arr == b).sum(axis=0)
    tot = cnts.sum(axis=0)
    cons_cols = tot >= max(3, (len(sps) + 1) // 2)
    if int(cons_cols.sum()) < 3:
        return core
    kept: dict[str, str] = {}
    for i, sp in enumerate(sps):
        row_a = arr[i]
        is_base = row_a < 4
        cb = np.flatnonzero(is_base)
        # In-place LOO subtract & restore (avoids copying cnts per species).
        cnts[row_a[cb], cb] -= 1
        tot_loo = tot - is_base.astype(np.int32)
        vc = cons_cols & (tot_loo >= 2)
        pairs = int((is_base & vc).sum())
        n_vc = int(vc.sum())
        if pairs > 0 and (pairs / max(1, n_vc)) >= min_cov:
            cons = np.argmax(cnts, axis=0)
            ident = int(((row_a == cons) & is_base & vc).sum()) / pairs
            if ident >= min_ident:
                kept[sp] = core[sp]
        cnts[row_a[cb], cb] += 1
    return kept


def build_element(task) -> tuple[list[tuple[str, str]] | None, dict]:
    payload, work, flank_trim_thr, min_core_ident, min_core_cov, protect_proximal, aligner, aligner_bin, mafft_retree, anchor_bp, realign_trimmed = task
    core, left, right, meta, ext = payload
    core = _filter_core_outliers(core, min_core_ident, min_core_cov)
    if len(core) < 4:
        return None, {"dropped": 1}
    # Drop columns that became all-gap after removing outlier rows (always keeps core frame-safe).
    core = _drop_all_gap_cols(core)
    if len(core[next(iter(core))]) < 3:
        return None, {"dropped": 1}
    try:
        anchor_l = _core_consensus_edge(core, "left", anchor_bp) if anchor_bp > 0 else ""
        anchor_r = _core_consensus_edge(core, "right", anchor_bp) if anchor_bp > 0 else ""
        if realign_trimmed and flank_trim_thr > 0.0:
            left_aln, trim_l = clean_and_realign_flank(
                {sp: left[sp] for sp in core}, anchor_l, "left", work,
                aligner, aligner_bin, mafft_retree, flank_trim_thr, protect_proximal,
                min_run=8, row_min_agree=0.45, allow_full_gap=False, realign=True,
            )
            right_aln, trim_r = clean_and_realign_flank(
                {sp: right[sp] for sp in core}, anchor_r, "right", work,
                aligner, aligner_bin, mafft_retree, flank_trim_thr, protect_proximal,
                min_run=8, row_min_agree=0.45, allow_full_gap=False, realign=True,
            )
        else:
            l_vals = [left[sp] for sp in core]
            r_vals = [right[sp] for sp in core]
            if len(set(l_vals)) == 1:
                left_aln = {sp: left[sp] for sp in core}
            else:
                left_rows = [(sp, left[sp] + anchor_l) for sp in core]
                left_aln = align_dna(left_rows, work, aligner, aligner_bin, mafft_retree)
                if anchor_l:
                    left_aln = _strip_anchor(left_aln, anchor_l, "left")
            if len(set(r_vals)) == 1:
                right_aln = {sp: right[sp] for sp in core}
            else:
                right_rows = [(sp, anchor_r + right[sp]) for sp in core]
                right_aln = align_dna(right_rows, work, aligner, aligner_bin, mafft_retree)
                if anchor_r:
                    right_aln = _strip_anchor(right_aln, anchor_r, "right")
            trim_l = None
            trim_r = None
    except Exception:
        return None, {"dropped_align": 1}
    sps_ok = [sp for sp in core if sp in left_aln and sp in right_aln]
    if len(sps_ok) < 4:
        return None, {"dropped": 1}
    l_len = len(left_aln[sps_ok[0]])
    r_len = len(right_aln[sps_ok[0]])
    sps_ok = [sp for sp in sps_ok if len(left_aln[sp]) == l_len and len(right_aln[sp]) == r_len]
    if len(sps_ok) < 4:
        return None, {"dropped": 1}
    left_aln = {sp: left_aln[sp] for sp in sps_ok}
    right_aln = {sp: right_aln[sp] for sp in sps_ok}

    if trim_l is None:
        if flank_trim_thr > 0.0:
            left_aln, trim_l = _trim_flank_row_counts(left_aln, "left", flank_trim_thr, protect_proximal=protect_proximal)
            right_aln, trim_r = _trim_flank_row_counts(right_aln, "right", flank_trim_thr, protect_proximal=protect_proximal)
        else:
            trim_l = {sp: 0 for sp in sps_ok}
            trim_r = {sp: 0 for sp in sps_ok}
    left_aln = _drop_all_gap_cols(left_aln)
    right_aln = _drop_all_gap_cols(right_aln)

    blocks = []
    for sp in sps_ok:
        chrom, strand, lo, hi = meta[sp]
        tl, tr = trim_l[sp], trim_r[sp]
        if strand == "+":
            lo_adj, hi_adj = lo + tl, hi - tr
        else:
            lo_adj, hi_adj = lo + tr, hi - tl
        blocks.append((f"{sp}.{chrom}{strand}:{lo_adj}-{hi_adj}",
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
    parser.add_argument("--flank-trim-thr", type=float, default=0.0,
                        help="trim outer low-agreement intron tails (e.g. 0.45) via symmetric 21-bp LOO consensus while keeping exact coords")
    parser.add_argument("--protect-proximal", type=int, default=14,
                        help="minimum proximal splice bases preserved per flank when --flank-trim-thr > 0")
    parser.add_argument("--min-core-ident", type=float, default=0.0,
                        help="drop species rows whose exon core LOO consensus identity is below this (e.g. 0.50)")
    parser.add_argument("--min-core-cov", type=float, default=0.0,
                        help="drop species rows whose exon core consensus coverage is below this (e.g. 0.50)")
    parser.add_argument("--max-core-len-diff", type=int, default=3,
                        help="reject flank gluing when |core_nongap - gff_exon_len| exceeds this (fixes wrong-isoform coord mismatches)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-species", type=int, default=4)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--aligner", choices=("disttbfast", "mafft", "famsa"), default="mafft",
                        help="DNA flank aligner (disttbfast=8.8x faster direct MAFFT --nuc C binary; famsa uses protein MIQS!)")
    parser.add_argument("--disttbfast-bin", default="disttbfast")
    parser.add_argument("--mafft-bin", default="mafft")
    parser.add_argument("--mafft-retree", type=int, default=1,
                        help="MAFFT --retree setting for short flanks (1=fastest, 2=balanced)")
    parser.add_argument("--anchor-bp", type=int, default=9,
                        help="exon-edge consensus anchor bp appended/prepended during flank alignment to pin GT-AG splice motifs (0 disables)")
    parser.add_argument("--realign-trimmed", action="store_true",
                        help="two-pass flank cleanup: trim divergent tails with min_run=8 + row_min_agree=0.45 and compact-realign")
    parser.add_argument("--famsa-bin", default="famsa")
    args = parser.parse_args()

    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    genes_cache = work / "genes.pkl"
    if genes_cache.exists():
        genes = pickle.loads(genes_cache.read_bytes())
    else:
        from build_exon_elements import parse_gff
        species_list = [l.strip() for l in args.species.read_text().splitlines() if l.strip()]
        gff_dir = args.data / "Gff"
        genes = {}
        for sp in species_list:
            gp = gff_dir / f"{sp}.gff"
            if gp.exists():
                genes[sp] = parse_gff(gp)
                print(f"  parsed {sp}: {len(genes[sp])} transcripts", flush=True)
        genes_cache.write_bytes(pickle.dumps(genes))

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
        # build_exon_elements.py strips the 3-bp terminal stop codon from CDS;
        # trim those 3 bp from the anchor's last exon so core_bounds() recovers
        # last exons and single-exon genes instead of returning None!
        anchor_ng = sum(1 for ch in anchor_seq if ch != "-")
        if h_ends and h_ends[-1] - anchor_ng == 3 and h_ends[-1] - h_starts[-1] >= 6:
            h_ends = list(h_ends)
            h_ends[-1] = anchor_ng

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
                core_seq = seq[col0:col1]
                core_ng = sum(1 for ch in core_seq if ch != "-")
                diff_bp = (ge - gs + 1) - core_ng
                # Mirror the 3-bp terminal stop-codon strip on each species' last
                # exon so the right flank begins flush at the stop codon (no gap).
                if match == len(s_geo) - 1 and diff_bp == 3 and (ge - gs + 1) >= 6:
                    if st == "+":
                        ge -= 3
                    else:
                        gs += 3
                    diff_bp = 0
                if abs(diff_bp) > args.max_core_len_diff:
                    continue
                ext = args.extend
                if st == "+":
                    l_lo, l_hi = gs - ext, gs - 1
                    r_lo, r_hi = ge + 1, ge + ext
                else:
                    l_lo, l_hi = ge + 1, ge + ext
                    r_lo, r_hi = gs - ext, gs - 1
                if l_lo < 1 or r_lo < 1:
                    continue
                core[sp] = core_seq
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
                if name is not None:
                    rows[name] = "".join(chunks)
                    name, chunks = None, []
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
    if not stopped:
        if name is not None:
            rows[name] = "".join(chunks)
        if rows:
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

    aln_work = Path(f"/dev/shm/gpn_flank_aln_{os.getpid()}") if Path("/dev/shm").is_dir() else work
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
        tasks.append((
            (kept, left, right, meta, args.extend),
            aln_work,
            args.flank_trim_thr,
            args.min_core_ident,
            args.min_core_cov,
            args.protect_proximal,
            args.aligner,
            args.disttbfast_bin if args.aligner == "disttbfast" else (args.mafft_bin if args.aligner == "mafft" else args.famsa_bin),
            args.mafft_retree,
            args.anchor_bp,
            args.realign_trimmed,
        ))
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

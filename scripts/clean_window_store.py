#!/usr/bin/env python3
"""Universal, clade-size-agnostic, 100% frame-safe MSA window cleaner.

Losslessly stitches overlapping sliding windows from an existing ``train.npy`` /
``validation.npy`` store back into contiguous alignment elements (verifying exact
64-bp overlap equality), applies relative-threshold cleaning that generalizes
identically across clades of arbitrary size (N=10..500, vertebrates/plants/insects/mollusks):

  1. Relative End-Trim: keeps columns covering >= max(4, ceil(trim_frac * n_pres))
     plus +-trim_pad bp proximal buffer (e.g. +-24 bp splice donor/acceptor/branchpoint),
     stripping bloated distal-intron noise without touching core exon reading frames.
  2. Frame-Safe Rare-Insertion Compaction: drops ultra-sparse insertion columns
     covered by < max(2, ceil(rare_ins_frac * n_pres)) species (<10% of present species).
     When --coding is set, any species whose dropped bases in a contiguous rare-insertion
     run are not a multiple of 3 is masked to GAP inside windows spanning that run,
     guaranteeing 0.0% frameshift corruption across all N species.
  3. Present-Species Gap Filter: keeps windows with >= max(4, ceil(min_pres_frac * N))
     present species whose mean gap fraction *among present species* is <= max_present_gap
     (so clean lineage-specific genes present in e.g. 20/50 species are never dropped).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from metazoangpn.data.window_clean import clean_element_windows
from scripts.elements_to_windows import COMP_TOK, StreamNpyWriter


def clean_split(
    src_dir: Path,
    dst_dir: Path,
    split: str,
    *,
    window: int = 128,
    step: int = 64,
    trim_frac: float = 0.40,
    trim_pad: int = 24,
    rare_ins_frac: float = 0.10,
    min_pres_frac: float = 0.20,
    max_present_gap: float = 0.35,
    coding: bool = True,
    chunk_rows: int = 65536,
) -> dict[str, object]:
    arr = np.load(src_dir / f"{split}.npy", mmap_mode="r")
    meta = pq.read_table(src_dir / f"{split}_meta.parquet")
    chroms_all = meta["chrom"].to_numpy(zero_copy_only=False)
    starts_all = meta["start"].to_numpy(zero_copy_only=False)
    strands_all = meta["strand"].to_numpy(zero_copy_only=False)
    n_rows, win_in, n_sp = arr.shape
    assert win_in == window, f"Expected window={window}, got {win_in}"

    writer = StreamNpyWriter(dst_dir / f"{split}.npy", (window, n_sp), dtype=np.uint8)
    meta_schema = pa.schema([
        ("chrom", pa.string()),
        ("start", pa.int64()),
        ("end", pa.int64()),
        ("strand", pa.string()),
    ])
    meta_writer = pq.ParquetWriter(str(dst_dir / f"{split}_meta.parquet"), meta_schema)
    meta_buf: list[tuple[str, int, int, str]] = []
    out_buf: list[np.ndarray] = []

    def flush_buffers() -> None:
        if out_buf:
            writer.write(np.stack(out_buf, axis=0))
            out_buf.clear()
        if meta_buf:
            c_l, s_l, e_l, st_l = zip(*meta_buf)
            meta_writer.write_table(
                pa.table({"chrom": c_l, "start": s_l, "end": e_l, "strand": st_l}, schema=meta_schema)
            )
            meta_buf.clear()

    n_elems = 0
    n_pos_in = 0
    n_win_pos_out = 0
    sum_gap = 0.0
    sum_pres_ug = 0.0
    cnt_pres_sp = 0
    out_coord = 0

    cur_parts: list[np.ndarray] = []
    prev_win: np.ndarray | None = None
    prev_chrom: str | None = None
    prev_start: int = -999999

    def finish_element() -> None:
        nonlocal n_elems, n_win_pos_out, sum_gap, sum_pres_ug, cnt_pres_sp, out_coord
        if not cur_parts:
            return
        n_elems += 1
        elem = np.concatenate(cur_parts, axis=0)
        cur_parts.clear()
        cleaned, _ = clean_element_windows(
            elem,
            window=window,
            step=step,
            trim_frac=trim_frac,
            trim_pad=trim_pad,
            rare_ins_frac=rare_ins_frac,
            min_pres_frac=min_pres_frac,
            max_present_gap=max_present_gap,
            coding=coding,
        )
        for w in cleaned:
            n_win_pos_out += 1
            sum_gap += float((w == 0).mean())
            ug = (w != 0).sum(axis=0)
            pr = ug > 0
            sum_pres_ug += float(ug[pr].sum())
            cnt_pres_sp += int(pr.sum())
            # Write + and - (revcomp) matching original window store layout
            w_rc = COMP_TOK[w[::-1]]
            out_buf.append(w)
            out_buf.append(w_rc)
            ch = f"clean_{out_coord // 10_000_000:04d}"
            st = out_coord % 10_000_000
            meta_buf.append((ch, st, st + window, "+"))
            meta_buf.append((ch, st, st + window, "-"))
            out_coord += step
            if len(out_buf) >= 16384:
                flush_buffers()

    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        sub_st = strands_all[r0:r1]
        pos_rel = np.flatnonzero(sub_st == "+")
        if pos_rel.size == 0:
            continue
        # Sequential read of the whole chunk (fast on NFS), then slice + rows in RAM
        chunk_arr = np.array(arr[r0:r1], dtype=np.uint8)
        sub_ch = chroms_all[r0:r1]
        sub_s = starts_all[r0:r1]
        for k in pos_rel:
            n_pos_in += 1
            w = chunk_arr[k]
            ch = str(sub_ch[k])
            st = int(sub_s[k])
            if (
                prev_win is not None
                and ch == prev_chrom
                and st == prev_start + step
                and np.array_equal(prev_win[step:], w[: window - step])
            ):
                cur_parts.append(w[window - step :])
            else:
                finish_element()
                cur_parts.append(w)
            prev_win = w
            prev_chrom = ch
            prev_start = st

    finish_element()
    flush_buffers()
    total_out = writer.close()
    meta_writer.close()
    return {
        "input_pos_windows": n_pos_in,
        "stitched_elements": n_elems,
        "output_windows": total_out,
        "kept_frac": round(n_win_pos_out / max(1, n_pos_in), 4),
        "mean_gap_frac": round(sum_gap / max(1, n_win_pos_out), 4),
        "mean_present_ug_bp": round(sum_pres_ug / max(1, cnt_pres_sp), 2),
        "window": window,
        "n_species": n_sp,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--trim-frac", type=float, default=0.40)
    ap.add_argument("--trim-pad", type=int, default=24)
    ap.add_argument("--rare-ins-frac", type=float, default=0.10)
    ap.add_argument("--min-pres-frac", type=float, default=0.20)
    ap.add_argument("--max-present-gap", type=float, default=0.35)
    ap.add_argument("--coding", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    if args.dst.exists():
        if not args.force:
            raise SystemExit(f"{args.dst} exists; pass --force")
        shutil.rmtree(args.dst)
    args.dst.mkdir(parents=True)

    splits_meta: dict[str, object] = {}
    for split in ("train", "validation"):
        if (args.src / f"{split}.npy").is_file():
            st = clean_split(
                args.src,
                args.dst,
                split,
                trim_frac=args.trim_frac,
                trim_pad=args.trim_pad,
                rare_ins_frac=args.rare_ins_frac,
                min_pres_frac=args.min_pres_frac,
                max_present_gap=args.max_present_gap,
                coding=args.coding,
            )
            splits_meta[split] = st
            print(f"[{args.dst.name} {split}] {st}", flush=True)

    if (args.src / "species_order.txt").is_file():
        shutil.copy2(args.src / "species_order.txt", args.dst / "species_order.txt")

    manifest = {
        "source_store": str(args.src),
        "trim_frac": args.trim_frac,
        "trim_pad": args.trim_pad,
        "rare_ins_frac": args.rare_ins_frac,
        "min_pres_frac": args.min_pres_frac,
        "max_present_gap": args.max_present_gap,
        "coding": bool(args.coding),
        "elapsed_sec": round(time.time() - t0, 2),
        "splits": splits_meta,
    }
    (args.dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE {args.dst} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

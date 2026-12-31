"""Stream element-level MSA FASTA directly into training window .npy stores.

Replaces the slow three-step ``cne_to_zarr -> build_windows -> export_windows``
chain with a single sequential pass over ``elements.fas``:

  - Uses a 256-byte C lookup table (A/C/G/T -> 1/2/3/4, anything else -> 0)
    to avoid Python per-character loops.
  - Streams contiguous ``uint8`` chunks directly to ``train.npy`` /
    ``validation.npy`` (no zarr compression churn, no giant memmap).
  - Writes ``train_meta.parquet`` / ``validation_meta.parquet`` using the same
    columns as ``export_windows.py`` (``chrom, start, end, strand``) so
    ``WindowDataset`` and ``make_mixed_store.py`` work without changes.
  - Supports ``--single-strand`` to halve disk/I/O when training applies
    on-the-fly random reverse-complement augmentation.

Example:
    PYTHONPATH=src python scripts/elements_to_windows.py \
      --elements data-root/raw/Mammalia_exon64/elements.fas \
      --spec configs/specs/Mammalia_exon64.json \
      --out data-root/windows/Mammalia_exon64 --force
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import numpy.lib.format as npfmt
import pyarrow as pa
import pyarrow.parquet as pq

from metazoangpn.data.common import (
    Packer,
    chrom_from_accession,
    iter_alignment_elements,
    orient_sequence,
)
from metazoangpn.data.specs import CladeSpec, resolve_spec
from metazoangpn.data.window_clean import clean_element_windows

# gpn.data.Tokenizer vocab: '-'=0, 'A'=1, 'C'=2, 'G'=3, 'T'=4, '?'=5
LUT = np.zeros(256, dtype=np.uint8)
for ch, tok in ((b"A", 1), (b"a", 1), (b"C", 2), (b"c", 2),
                (b"G", 3), (b"g", 3), (b"T", 4), (b"t", 4)):
    LUT[ch[0]] = tok
COMP_TOK = np.array([0, 4, 3, 2, 1, 5], dtype=np.uint8)


class StreamNpyWriter:
    """Append-only streaming writer for a .npy array with fixed trailing shape."""

    def __init__(self, path: Path, tail_shape: tuple[int, ...], dtype=np.uint8) -> None:
        self.path = path
        self.tail_shape = tail_shape
        self.dtype = np.dtype(dtype)
        self.count = 0
        self.handle = path.open("wb")
        # Reserve fixed 128-byte v1.0 header space so we can patch shape cleanly at close.
        self._header_len = 128
        self.handle.write(b"\x00" * self._header_len)

    def write(self, arr: np.ndarray) -> None:
        if arr.shape[0] == 0:
            return
        self.handle.write(np.ascontiguousarray(arr, dtype=self.dtype).tobytes())
        self.count += int(arr.shape[0])

    def close(self) -> int:
        header = {
            "descr": npfmt.dtype_to_descr(self.dtype),
            "fortran_order": False,
            "shape": (self.count, *self.tail_shape),
        }
        buf = bytearray()
        # Construct exact numpy 1.0 header padded to self._header_len bytes
        import io
        bio = io.BytesIO()
        npfmt.write_array_header_1_0(bio, header)
        raw = bio.getvalue()
        if len(raw) > self._header_len:
            # Extremely unlikely unless header string overflows 128 bytes
            self.handle.close()
            raise RuntimeError(f"Header ({len(raw)} B) exceeded reserved {self._header_len} B")
        # Pad spaces before trailing newline so length == self._header_len
        assert raw.endswith(b"\n")
        # Update uint16 header_len field (bytes 8:10) and pad spaces before '\n'
        magic_ver = raw[:8]
        body = raw[10:-1] + b" " * (self._header_len - len(raw)) + b"\n"
        new_hlen = len(body).to_bytes(2, "little")
        final_header = magic_ver + new_hlen + body
        assert len(final_header) == self._header_len
        self.handle.seek(0)
        self.handle.write(final_header)
        self.handle.close()
        return self.count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--clade", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--step", type=int, default=64)
    parser.add_argument("--validation-frac", type=float, default=0.05)
    parser.add_argument("--holdout-chroms", default=None)
    parser.add_argument("--split-species", default="Homo_sapiens")
    parser.add_argument("--single-strand", action="store_true",
                        help="write '+' strand only (halves disk/I/O; pair with on-the-fly revcomp)")
    parser.add_argument("--min-col-species", type=int, default=0,
                        help="trim/drop columns with fewer than max(this, ceil(min_col_frac * n_present)) non-gap bases (0 disables)")
    parser.add_argument("--min-col-frac", type=float, default=0.0,
                        help="fraction of present species required per column when --min-col-species > 0")
    parser.add_argument("--drop-sparse-cols", action="store_true",
                        help="drop all sparse columns (use for non-coding CNEs only; do NOT use on coding exons)")
    parser.add_argument("--drop-empty-cols", action="store_true",
                        help="drop all-gap (0-base) columns only; safe for coding exons (never removes real bases)")
    parser.add_argument("--min-elem-len", type=int, default=0,
                        help="if >0 and < window, center-pad short elements (e.g. 64<=L<128 conserved CNEs) with GAP to window")
    parser.add_argument("--max-gap-frac", type=float, default=1.0,
                        help="drop windows whose gap fraction across all N species exceeds this (e.g. 0.70)")
    parser.add_argument("--universal-clean", action="store_true",
                        help="apply universal clade-agnostic frame-safe relative cleaning (trim_frac/rare_ins_frac/max_present_gap)")
    parser.add_argument("--trim-frac", type=float, default=0.40)
    parser.add_argument("--trim-pad", type=int, default=24)
    parser.add_argument("--rare-ins-frac", type=float, default=0.10)
    parser.add_argument("--min-pres-frac", type=float, default=0.20)
    parser.add_argument("--max-present-gap", type=float, default=0.35)
    parser.add_argument("--coding", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    spec: CladeSpec = resolve_spec(args.clade or "", args.spec)
    if args.clade is None:
        args.clade = spec.name
    sp_index = spec.index()
    n_species = spec.n_species
    window, step = args.window, args.step

    if args.out.exists():
        if not args.force:
            raise SystemExit(f"{args.out} exists; pass --force")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    holdout = (
        {c.strip() for c in args.holdout_chroms.split(",") if c.strip()}
        if args.holdout_chroms else None
    )
    rng = np.random.default_rng(args.seed)
    packer = Packer(spec.pseudo_chrom_len)

    writers = {
        s: StreamNpyWriter(args.out / f"{s}.npy", (window, n_species), dtype=np.uint8)
        for s in ("train", "validation")
    }
    meta_schema = pa.schema([
        ("chrom", pa.string()),
        ("start", pa.int64()),
        ("end", pa.int64()),
        ("strand", pa.string()),
    ])
    meta_writers = {
        s: pq.ParquetWriter(str(args.out / f"{s}_meta.parquet"), meta_schema)
        for s in ("train", "validation")
    }
    meta_bufs: dict[str, list[tuple[str, int, int, str]]] = {"train": [], "validation": []}
    elem_counts = {"train": 0, "validation": 0}
    FLUSH_META = 100_000

    def flush_meta(split: str) -> None:
        buf = meta_bufs[split]
        if not buf:
            return
        chroms, starts, ends, strands = zip(*buf)
        table = pa.table(
            {"chrom": chroms, "start": starts, "end": ends, "strand": strands},
            schema=meta_schema,
        )
        meta_writers[split].write_table(table)
        buf.clear()

    n_seen = 0
    n_win_dropped_gap = 0
    n_cols_dropped = 0
    n_short_padded = 0
    sum_win_gap = 0.0
    n_win_kept = 0
    min_req = args.min_elem_len if (0 < args.min_elem_len < window) else window
    for element in iter_alignment_elements(str(args.elements), spec, args.limit):
        if element.span < min_req:
            continue
        flip = element.has_ref and element.strand == "-"
        orient = "-" if flip else "+"
        block = np.zeros((element.span, n_species), dtype=np.uint8)
        for sp, _, _, _, _, seq in element.rows:
            col = sp_index.get(sp)
            if col is None:
                continue
            oriented = orient_sequence(seq, orient)
            raw = np.frombuffer(oriented.encode("ascii", "replace"), dtype=np.uint8)
            block[:, col] = LUT[raw]
        n_present = int((block != 0).any(axis=0).sum())

        if args.drop_empty_cols:
            nonempty = (block != 0).any(axis=1)
            if not nonempty.all():
                n_cols_dropped += int((~nonempty).sum())
                block = block[nonempty]
        if block.shape[0] < min_req:
            continue
        if args.min_col_species > 0:
            col_cov = (block != 0).sum(axis=1)
            thr = max(args.min_col_species, int(np.ceil(args.min_col_frac * n_present)))
            valid_cols = np.where(col_cov >= thr)[0]
            if valid_cols.size < min_req:
                n_cols_dropped += block.shape[0] - int(valid_cols.size)
                continue
            if args.drop_sparse_cols:
                n_cols_dropped += block.shape[0] - int(valid_cols.size)
                block = block[valid_cols]
            else:
                lo, hi = int(valid_cols[0]), int(valid_cols[-1]) + 1
                n_cols_dropped += block.shape[0] - (hi - lo)
                block = block[lo:hi]
        eff_span = block.shape[0]
        if eff_span < min_req:
            continue

        if args.universal_clean:
            cleaned_w, cleaned_o = clean_element_windows(
                block,
                window=window,
                step=step,
                trim_frac=args.trim_frac,
                trim_pad=args.trim_pad,
                rare_ins_frac=args.rare_ins_frac,
                min_pres_frac=args.min_pres_frac,
                max_present_gap=args.max_present_gap,
                coding=args.coding,
            )
            if not cleaned_w:
                n_win_dropped_gap += 1
                continue
            wins = np.stack(cleaned_w, axis=0)
            offsets = np.array(cleaned_o, dtype=np.int64)
            win_gaps = (wins == 0).mean(axis=(1, 2))
            eff_span = block.shape[0]
        elif eff_span < window:
            # Measure gap fraction on unpadded element columns so short high-identity CNEs pass fairly.
            unpadded_gap = float((block == 0).mean())
            if args.max_gap_frac < 1.0 and unpadded_gap > args.max_gap_frac:
                n_win_dropped_gap += 1
                continue
            padded = np.zeros((window, n_species), dtype=np.uint8)
            pad_l = (window - eff_span) // 2
            padded[pad_l : pad_l + eff_span] = block
            wins = padded[None, :, :]  # (1, window, n_species)
            offsets = np.array([0], dtype=np.int64)
            win_gaps = np.array([unpadded_gap], dtype=np.float64)
            n_short_padded += 1
        else:
            offsets = np.arange(0, eff_span - window + 1, step)
            # (n_win, n_species, window) -> (n_win, window, n_species)
            wins = np.lib.stride_tricks.sliding_window_view(block, window, axis=0)[offsets]
            wins = np.transpose(wins, (0, 2, 1))
            if args.max_gap_frac < 1.0:
                win_gaps = (wins == 0).mean(axis=(1, 2))
                keep_mask = win_gaps <= args.max_gap_frac
                n_win_dropped_gap += int((~keep_mask).sum())
                if not keep_mask.any():
                    continue
                wins = wins[keep_mask]
                offsets = offsets[keep_mask]
                win_gaps = win_gaps[keep_mask]
            else:
                win_gaps = (wins == 0).mean(axis=(1, 2))
        sum_win_gap += float(win_gaps.sum())
        n_win_kept += int(len(win_gaps))

        if spec.layout == "packed":
            chrom, start0 = packer.put(eff_span)
        else:
            if not element.has_ref:
                raise SystemExit("alignment layout requires ref skeleton")
            chrom, start0 = element.chrom, element.start0

        if holdout is not None:
            cname = None
            for row in element.rows:
                if row[0] == args.split_species:
                    cname = chrom_from_accession(row[1]) or row[1]
                    break
            split = "validation" if cname in holdout else "train"
        else:
            split = "validation" if rng.random() < args.validation_frac else "train"
        elem_counts[split] += 1
        if args.single_strand:
            writers[split].write(wins)
            for off in offsets.tolist():
                st = start0 + off
                meta_bufs[split].append((chrom, st, st + window, "+"))
        else:
            wins_rc = COMP_TOK[wins[:, ::-1, :]]
            # interleave + and - matching build_windows.py order
            both = np.empty((wins.shape[0] * 2, window, n_species), dtype=np.uint8)
            both[0::2] = wins
            both[1::2] = wins_rc
            writers[split].write(both)
            for off in offsets.tolist():
                st = start0 + off
                meta_bufs[split].append((chrom, st, st + window, "+"))
                meta_bufs[split].append((chrom, st, st + window, "-"))

        if len(meta_bufs[split]) >= FLUSH_META:
            flush_meta(split)

        n_seen += 1
        if n_seen % 25000 == 0:
            print(f"  elements={n_seen:,} train_win={writers['train'].count:,} val_win={writers['validation'].count:,} ({time.time()-t0:.1f}s)", flush=True)

    splits_summary = {}
    for s in ("train", "validation"):
        flush_meta(s)
        meta_writers[s].close()
        total = writers[s].close()
        splits_summary[s] = {
            "elements": elem_counts[s],
            "windows": total,
            "window": window,
            "n_species": n_species,
        }

    mean_gap = round(sum_win_gap / max(n_win_kept, 1), 4)
    (args.out / "species_order.txt").write_text("\n".join(spec.species) + "\n")
    manifest = {
        "clade": args.clade,
        "anchor": spec.anchor,
        "source": str(args.elements),
        "single_strand": args.single_strand,
        "validation_frac": args.validation_frac,
        "holdout_chroms": args.holdout_chroms,
        "min_col_species": args.min_col_species,
        "min_col_frac": args.min_col_frac,
        "drop_sparse_cols": args.drop_sparse_cols,
        "max_gap_frac": args.max_gap_frac,
        "cols_dropped": n_cols_dropped,
        "short_padded": n_short_padded,
        "min_elem_len": args.min_elem_len,
        "windows_dropped_gap": n_win_dropped_gap,
        "mean_gap_frac": mean_gap,
        "mean_species_per_col": round((1.0 - mean_gap) * n_species, 2),
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 2),
        "splits": splits_summary,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()

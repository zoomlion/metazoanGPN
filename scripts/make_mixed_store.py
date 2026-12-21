"""Mix two window stores into one training store at a fixed window ratio.

Windows are sampled without replacement from each store and copied in
contiguous blocks (vectorised, so multi-million-row stores stay fast).  Row order
is not shuffled: the training sampler shuffles anyway.

Example
-------
    python scripts/make_mixed_store.py \
      --a data-root/windows/Amniota_ext64_new --b data-root/windows/Amniota_exon \
      --ratio 0.5 --out data-root/windows/Amniota_mix --seed 0
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import numpy.lib.format as npfmt
import pandas as pd

CHUNK = 65536


def load_meta(store: Path, split: str) -> pd.DataFrame:
    return pd.read_parquet(store / f"{split}_meta.parquet", columns=["chrom", "start", "end", "strand"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True, help="first store (CNE)")
    parser.add_argument("--b", type=Path, required=True, help="second store (exon)")
    parser.add_argument("--ratio", type=float, default=0.5, help="share taken from --a")
    parser.add_argument("--all", action="store_true",
                        help="use every window from both stores (natural proportions)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.out.exists():
        if not args.force:
            raise SystemExit(f"{args.out} exists; pass --force")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    rng = np.random.default_rng(args.seed)
    manifest = {"source": {"a": str(args.a), "b": str(args.b), "ratio_a": args.ratio}, "splits": {}}

    for split in ("train", "validation"):
        a_path, b_path = args.a / f"{split}.npy", args.b / f"{split}.npy"
        if not (a_path.exists() and b_path.exists()):
            continue
        a = np.load(a_path, mmap_mode="r")
        b = np.load(b_path, mmap_mode="r")
        dtype, tail = a.dtype, a.shape[1:]
        len_a, len_b = len(a), len(b)
        del a, b
        if args.all:
            n_a, n_b = len_a, len_b
            idx_a = np.arange(len_a)
            idx_b = np.arange(len_b)
        else:
            total_cap = min(len_a / args.ratio if args.ratio > 0 else len_a,
                            len_b / (1 - args.ratio) if args.ratio < 1 else len_b)
            n_a = min(len_a, int(round(total_cap * args.ratio)))
            n_b = min(len_b, int(total_cap) - n_a)
            idx_a = np.sort(rng.choice(len_a, size=n_a, replace=False))
            idx_b = np.sort(rng.choice(len_b, size=n_b, replace=False))

        # Write with an explicit .npy header + chunked file writes: a 5.6 GB
        # memmap plus the two source memmaps exceed the 10 GB address-space cap.
        shape = (n_a + n_b, *tail)
        with open(args.out / f"{split}.npy", "wb") as handle:
            npfmt.write_array_header_1_0(
                handle,
                {"descr": npfmt.dtype_to_descr(dtype), "fortran_order": False,
                 "shape": shape},
            )
            for path, indices in ((a_path, idx_a), (b_path, idx_b)):
                source = np.load(path, mmap_mode="r")
                for start in range(0, len(indices), CHUNK):
                    chunk = indices[start : start + CHUNK]
                    handle.write(np.ascontiguousarray(source[chunk]).tobytes())
                del source

        meta_a = load_meta(args.a, split).iloc[idx_a].copy()
        meta_a["category"] = "cne"
        meta_b = load_meta(args.b, split).iloc[idx_b].copy()
        meta_b["category"] = "exon"
        meta = pd.concat([meta_a, meta_b], ignore_index=True)
        meta.to_parquet(args.out / f"{split}_meta.parquet", index=False)
        manifest["splits"][split] = {
            "windows": int(n_a + n_b), "from_a": int(n_a), "from_b": int(n_b),
            "window": int(tail[0]), "n_species": int(tail[1]),
        }
        print(f"{split}: a={n_a} b={n_b} total={n_a + n_b}", flush=True)

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

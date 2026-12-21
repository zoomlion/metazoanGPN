"""Derive clades for masking from the measured within-panel base identity.

Two species belong to the same clade when their bases agree more often than
``--threshold`` on the training windows.  Masking a clade whole prevents the
model from copying a masked base from a near-identical relative.  The threshold
is a property of the panel (identity is dimensionless and bounded), so a new
panel only requires re-running this script.

Example
-------
    python scripts/build_clades.py --store data-root/windows/Amniota_mix64_all \
      --species-order data-root/prepared-phylo-dist/Amniota_ext64_new/species.txt \
      --threshold 0.9 --out data-root/windows/Amniota_mix64_all/clades.npy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--species-order", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--n-windows", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    species = [l.strip() for l in args.species_order.read_text().splitlines() if l.strip()]
    n = len(species)
    windows = np.load(args.store / "train.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(windows), size=min(args.n_windows, len(windows)), replace=False))
    x = np.asarray(windows[idx]).astype(np.int8)
    valid = x != 0

    identity = np.eye(n, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            both = valid[:, :, i] & valid[:, :, j]
            same = both & (x[:, :, i] == x[:, :, j])
            denom = int(both.sum())
            identity[i, j] = identity[j, i] = same.sum() / denom if denom else 0.0

    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if identity[i, j] >= args.threshold:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    clades = np.zeros((len(groups), n), dtype=bool)
    names = []
    for k, members in enumerate(groups.values()):
        clades[k, members] = True
        names.append([species[i] for i in members])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, clades)
    meta = {"threshold": args.threshold, "n_species": n, "clades": names,
            "identity_min": float(identity[np.triu_indices(n, 1)].min()),
            "identity_max": float(identity[np.triu_indices(n, 1)].max())}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    sizes = sorted((len(v) for v in names), reverse=True)
    print(f"clades: {len(names)}  sizes {sizes}")
    for members in names:
        if len(members) > 1:
            print("  ", members)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

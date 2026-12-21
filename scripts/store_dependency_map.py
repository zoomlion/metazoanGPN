"""Nucleotide dependency map for a window taken from a prepared store.

Prints the lag profile (mean dependency at offset k) which makes codon-periodic
structure visible as a peak at lag 3, and optionally saves the map.

Example
-------
    PYTHONPATH=src:scripts python scripts/store_dependency_map.py \
      --model outputs/axial-amniota/model.pt \
      --store data-root/windows/Amniota_exon --index 0 \
      --phylo data-root/prepared-phylo-dist/Amniota_exton \
      --species-order data-root/prepared-phylo-dist/Amniota_exon/species.txt \
      --query-species Homo_sapiens --out /tmp/exon_map.npy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from metazoangpn.models.axial import GAP, AxialMSA
from cne_dependency_fast import block_scores, forward_all


def lag_profile(dependency: np.ndarray, max_lag: int = 20) -> dict[int, float]:
    length = dependency.shape[0]
    profile = {}
    for lag in range(1, min(max_lag, length - 1) + 1):
        values = np.array([dependency[i, i + lag] for i in range(length - lag)])
        values = values[np.isfinite(values)]
        profile[lag] = float(values.mean()) if len(values) else float("nan")
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--species-order", type=Path, required=True)
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    species = [line.strip() for line in args.species_order.read_text().splitlines() if line.strip()]
    query = species.index(args.query_species)
    window = np.load(args.store / f"{args.split}.npy", mmap_mode="r")[args.index].astype(np.int64)

    pairwise = torch.tensor(
        np.load(args.phylo / "pairwise.npy"), dtype=torch.float32, device=args.device
    )
    model = AxialMSA(len(species), args.window, dim=512, heads=8, layers=8, ffn=2048)
    state = torch.load(args.model, map_location="cpu")
    if all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: v for key, v in state.items()}
    model.load_state_dict(state)
    model.eval().to(args.device)

    if (window[:, query] == GAP).all():
        raise SystemExit("query species absent in this window")

    ref = forward_all(model, [window], query, pairwise, torch.device(args.device), args.batch_size)[0]
    dependency = np.full((args.window, args.window), np.nan, dtype=np.float32)
    for position in range(args.window):
        base = int(window[position, query])
        if base == GAP:
            continue
        probes = []
        for alt in range(1, 5):
            if alt == base:
                continue
            probe = window.copy()
            probe[position, query] = alt
            probes.append(probe)
        for row in forward_all(model, probes, query, pairwise, torch.device(args.device), args.batch_size):
            dependency[position] = np.max(np.abs(row - ref), axis=-1)

    scores = block_scores(dependency)
    profile = lag_profile(dependency)
    mult = [profile[k] for k in (3, 6, 9, 12) if k in profile]
    neigh = [profile[k] for k in (4, 5, 7, 8, 10, 11, 13) if k in profile]
    periodicity = {
        "multiples_of_3": round(float(np.mean(mult)), 5) if mult else None,
        "neighbours": round(float(np.mean(neigh)), 5) if neigh else None,
        "ratio": round(float(np.mean(mult) / np.mean(neigh)), 3) if mult and neigh else None,
    }
    result = {
        "store": str(args.store),
        "index": args.index,
        "block_mean": float(np.nanmean(scores)),
        "lag_profile": {str(k): round(v, 5) for k, v in profile.items()},
        "periodicity": periodicity,
        "codon_peak": {
            "lag3_over_lag2": round(profile[3] / profile[2], 3) if profile.get(2) else None,
            "lag3_over_lag4": round(profile[3] / profile[4], 3) if profile.get(4) else None,
        },
    }
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out, dependency)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

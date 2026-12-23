"""Masked-base recovery for an Axial checkpoint on one panel split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from metazoangpn.models.axial import (
    AxialMSA,
    GAP,
    MASK_ID,
    resolve_arch_kwargs,
    resolve_col_attention_flags,
    resolve_dist_scale,
    resolve_stats_dim,
)


def load_state(path: Path, model: torch.nn.Module) -> None:
    state = torch.load(path, map_location="cpu")
    if any(key.startswith("module.") for key in state):
        state = {key[len("module.") :]: value for key, value in state.items()}
    model.load_state_dict(state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--species-order", type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--ffn", type=int, default=2048)
    parser.add_argument("--dist-scale", type=float, default=None)
    parser.add_argument("--species-stats", type=Path, default=None)
    parser.add_argument("--mask-key-shield", action="store_true", default=None)
    parser.add_argument("--deadzone-tau", type=float, default=None)
    parser.add_argument("--target-species", help="comma-separated names; default all")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    species_path = args.species_order or (args.phylo / "species.txt")
    species = [line.strip() for line in species_path.read_text().splitlines() if line.strip()]
    tokens = np.load(args.store / f"{args.split}.npy", mmap_mode="r")
    pairwise = torch.tensor(
        np.load(args.phylo / "pairwise.npy"), dtype=torch.float32, device=args.device
    )
    if pairwise.shape[0] != len(species):
        raise SystemExit("pairwise size != species order")
    half = args.window // 2
    dist_scale = resolve_dist_scale(args.model, args.dist_scale)
    mask_key_shield, deadzone_tau = resolve_col_attention_flags(
        args.model, args.mask_key_shield, args.deadzone_tau
    )
    stats_dim = resolve_stats_dim(args.model)
    species_stats_gpu = None
    if stats_dim > 0:
        st_path = args.species_stats or (args.phylo / "species_stats.npy")
        if st_path.is_file():
            species_stats_gpu = torch.from_numpy(np.load(st_path).astype(np.float32)).to(args.device)
        else:
            print(f"WARNING: stats_dim={stats_dim} but {st_path} not found; passing zeros", flush=True)
            species_stats_gpu = torch.zeros((len(species), stats_dim), dtype=torch.float32, device=args.device)
    arch = resolve_arch_kwargs(args.model)
    model = AxialMSA(
        len(species), args.window,
        dim=int(arch["dim"]), heads=int(arch["heads"]),
        layers=int(arch["layers"]), ffn=int(arch["ffn"]),
        stats_dim=stats_dim,
        fix_gap_pos=bool(arch["fix_gap_pos"]),
        multiscale_rope=bool(arch["multiscale_rope"]),
        local_homolog_feats=bool(arch["local_homolog_feats"]),
        col_gate=bool(arch["col_gate"]),
        col_prior=float(arch["col_prior"]),
        ffn_type=str(arch["ffn_type"]),
    )
    load_state(args.model, model)
    model.eval().to(args.device)

    targets = (
        [name.strip() for name in args.target_species.split(",")]
        if args.target_species
        else species
    )
    rng = np.random.default_rng(0)
    n = min(args.samples, len(tokens))
    indices = rng.choice(len(tokens), size=n, replace=False)
    result: dict[str, object] = {"panel": args.store.name, "split": args.split, "n": int(n), "species": {}}
    for name in targets:
        if name not in species:
            continue
        s = species.index(name)
        correct = 0
        total = 0
        for start in range(0, len(indices), args.batch):
            batch = np.sort(indices[start : start + args.batch])
            batch_tokens = torch.from_numpy(np.asarray(tokens[batch]).astype(np.int64)).to(args.device)
            present = (batch_tokens != GAP).any(dim=1)
            truth = batch_tokens[:, half, s].clone()
            valid = truth != GAP
            if not valid.any():
                continue
            inp = batch_tokens.clone()
            inp[:, half, s] = MASK_ID
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(
                    inp, pairwise, present,
                    dist_scale=dist_scale,
                    species_stats=species_stats_gpu,
                    mask_key_shield=mask_key_shield,
                    deadzone_tau=deadzone_tau,
                    query_pos=half, query_species=s,
                )
            pred = logits[:, 1:5].argmax(dim=-1) + 1
            correct += int((pred[valid] == truth[valid]).sum())
            total += int(valid.sum())
        result["species"][name] = {  # type: ignore[index]
            "acc": float(correct / total) if total else None,
            "n": total,
        }
    if result["species"]:  # type: ignore[truthiness]
        values = [entry["acc"] for entry in result["species"].values() if entry["acc"] is not None]  # type: ignore[union-attr]
        result["mean_acc"] = float(np.mean(values)) if values else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Official-style nucleotide-dependency map for a real CNE window.

Computes the categorical Jacobian (substitution-based) over a 128-bp CNE
window: for every target position, mask it in all species, substitute the
query-species base at every other position into the three alternatives, and
record the maximum absolute log-odds change.  Known PWM hits are drawn along
the diagonal, mirroring the dependency-map figures of Tomaz da Silva et al.

Example:
    PYTHONPATH=src:repo/src python scripts/cne_dependency_map.py \
      --model outputs/axial-gnatho/model.pt \
      --elements data-root/raw/Gnathostomata_genome \
      --species-order data-root/raw/Gnathostomata_genome/species.txt \
      --phylo data-root/prepared-phylo-dist/Gnathostomata_genome_order \
      --vertebrates benchmark/data/motifs/JASPAR2024_vertebrates.jaspar \
      --plants benchmark/data/motifs/JASPAR2024_plants.jaspar \
      --chrom chr7 --start 2363524 --end 2363671 \
      --motif-ids MA0035.5,MA0158.2,MA0098.4,MA0143.5 \
      --out-dir benchmark/results/tfbs/cne_dependency
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

from gpn.data import Tokenizer
from metazoangpn.models.axial import GAP, MASK_ID, AxialMSA

from tfbs_benchmark_pwm import (
    block_matrix,
    parse_jaspar,
    pfm_to_prob,
)
from tfbs_perturbation import scan_pwm
from nucleotide_dependency import forward_probs


COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--species-order", type=Path, required=True)
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--vertebrates", type=Path, required=True)
    parser.add_argument("--plants", type=Path, required=True)
    parser.add_argument("--chrom", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--motif-ids", required=True)
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--pwm-threshold", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    species = [line.strip() for line in args.species_order.read_text().splitlines() if line.strip()]
    query = species.index(args.query_species)
    tokenizer = Tokenizer()
    pairwise = torch.tensor(np.load(args.phylo / "pairwise.npy"), dtype=torch.float32, device=args.device)

    model = AxialMSA(len(species), args.window, dim=512, heads=8, layers=8, ffn=2048)
    state = torch.load(args.model, map_location="cpu")
    if all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    model.load_state_dict(state)
    model.eval().to(args.device)

    matrices = {}
    matrices.update(parse_jaspar(args.vertebrates))
    matrices.update(parse_jaspar(args.plants))
    motif_ids = [item.strip() for item in args.motif_ids.split(",") if item.strip()]
    motifs = []
    for motif_id in motif_ids:
        if motif_id in matrices:
            motifs.append({"id": motif_id, "name": matrices[motif_id]["name"],
                           "prob": pfm_to_prob(matrices[motif_id]["pfm"])})

    from metazoangpn.evaluation.vep import load_index, parse_block

    index = load_index(args.elements / "elements.tsv")
    block = None
    for chrom, intervals in index.items():
        if chrom != args.chrom:
            continue
        for start0, end0, offset, nbytes in intervals:
            if start0 == args.start and end0 == args.end:
                block = parse_block(args.elements / "element_cne_genome.fas", offset, nbytes)
                break
        if block is not None:
            break
    if block is None:
        raise SystemExit(f"element {args.chrom}:{args.start}-{args.end} not found")

    matrix = block_matrix(block, species, tokenizer)
    if matrix is None or matrix.shape[0] < args.window:
        raise SystemExit("element shorter than window")
    window = matrix[: args.window]
    if (window[:, query] == GAP).any():
        # find a gap-free window
        found = None
        for start in range(0, matrix.shape[0] - args.window + 1):
            candidate = matrix[start : start + args.window]
            if (candidate[:, query] != GAP).all():
                found = candidate
                offset = start
                break
        if found is None:
            raise SystemExit("no gap-free query window")
        window = found
        print(f"shifted window start by {offset}", flush=True)

    ref_ids = window[:, query].copy()
    dependency = np.full((args.window, args.window), np.nan, dtype=np.float32)
    print(f"computing {args.window}x{args.window} dependency map", flush=True)
    for target in range(args.window):
        base_probe = window.copy()
        base_probe[target, :] = MASK_ID
        ref_probs = forward_probs(model, [base_probe], target, query, pairwise, torch.device(args.device), batch_size=args.batch_size)[0]
        probes: list[np.ndarray] = []
        meta: list[tuple[int, int]] = []
        for query_position in range(args.window):
            if query_position == target:
                continue
            reference_base = int(ref_ids[query_position])
            for base_id in range(1, 5):
                if base_id == reference_base:
                    continue
                probe = base_probe.copy()
                probe[query_position, query] = base_id
                probes.append(probe)
                meta.append((query_position, base_id))
        probs = forward_probs(model, probes, target, query, pairwise, torch.device(args.device), batch_size=args.batch_size)
        for (query_position, base_id), row in zip(meta, probs):
            log_odds = row - ref_probs
            dependency[query_position, target] = float(np.max(np.abs(log_odds)))
        if (target + 1) % 16 == 0:
            print(f"  target {target + 1}/{args.window}", flush=True)

    # PWM hits on the query sequence
    sequence = window[:, query]
    hits = []
    for motif in motifs:
        hit = scan_pwm(sequence, motif["prob"], background=0.25)
        if hit and hit[2] >= args.pwm_threshold:
            hits.append({"id": motif["id"], "name": motif["name"], "start": hit[0],
                         "stop": hit[0] + motif["prob"].shape[1], "strand": hit[1], "score": hit[2]})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "dependency.npy", dependency)
    with (args.out_dir / "meta.json").open("w") as handle:
        json.dump({
            "chrom": args.chrom, "start": args.start, "end": args.end,
            "query_species": args.query_species, "hits": hits,
        }, handle, indent=2)

    fig, (track_ax, ax) = plt.subplots(
        2, 1, figsize=(8.5, 8.0), gridspec_kw={"height_ratios": [1, 8]}, sharex=True
    )
    # top track
    track_ax.set_xlim(0, args.window)
    track_ax.set_ylim(0, 1)
    track_ax.set_yticks([])
    track_ax.set_ylabel("motifs")
    for index_hit, hit in enumerate(hits):
        color = COLORS[index_hit % len(COLORS)]
        track_ax.add_patch(Rectangle((hit["start"], 0.15), hit["stop"] - hit["start"], 0.7,
                                     color=color, alpha=0.75))
        track_ax.text((hit["start"] + hit["stop"]) / 2, 0.5, hit["name"], ha="center", va="center",
                      fontsize=7, rotation=90, color="white")
    track_ax.set_title(f"{args.chrom}:{args.start}-{args.end}  dependency map  (query={args.query_species})",
                       fontsize=9)

    im = ax.imshow(dependency, cmap="magma", aspect="auto", origin="upper")
    ax.set_xlabel("target position")
    ax.set_ylabel("query position")
    for index_hit, hit in enumerate(hits):
        color = COLORS[index_hit % len(COLORS)]
        ax.add_patch(Rectangle((hit["start"] - 0.5, hit["start"] - 0.5),
                               hit["stop"] - hit["start"], hit["stop"] - hit["start"],
                               fill=False, edgecolor=color, linewidth=1.4))
    fig.colorbar(im, ax=ax, label="max |log-odds|", fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(args.out_dir / "cne_dependency_map.png", dpi=220)
    plt.close(fig)

    print("hits:", hits, flush=True)
    print(f"wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

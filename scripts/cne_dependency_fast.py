"""Fast nucleotide-dependency map and comparison with the slow per-target map.

Fast version: substitute the query base and read the model's output at every
target position in one forward (no per-target masking).  Cost O(3L) forwards
instead of O(3L^2).  Compare against the slow per-target-masked map.

Example:
    PYTHONPATH=src:repo/src python scripts/cne_dependency_fast.py \
      --model outputs/axial-gnatho/model.pt \
      --elements data-root/raw/Gnathostomata_genome \
      --species-order data-root/raw/Gnathostomata_genome/species.txt \
      --phylo data-root/prepared-phylo-dist/Gnathostomata_genome_order \
      --vertebrates benchmark/data/motifs/JASPAR2024_vertebrates.jaspar \
      --plants benchmark/data/motifs/JASPAR2024_plants.jaspar \
      --chrom chr7 --start 2363524 --end 2363671 \
      --slow-map benchmark/results/tfbs/cne_dependency/dependency.npy \
      --out-dir benchmark/results/tfbs/cne_dependency
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from gpn.data import Tokenizer
from metazoangpn.models.axial import GAP, MASK_ID, AxialMSA

from tfbs_benchmark_pwm import block_matrix, parse_jaspar, pfm_to_prob
from tfbs_perturbation import scan_pwm


def forward_all(
    model: AxialMSA,
    probes: list[np.ndarray],
    query: int,
    pairwise: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    outputs = []
    for offset in range(0, len(probes), batch_size):
        chunk = probes[offset : offset + batch_size]
        tokens = torch.from_numpy(np.stack(chunk)).to(device)
        present = (tokens != GAP).any(dim=1)
        with torch.no_grad():
            logits = model(tokens, pairwise, present, dist_scale=None)
            logp = logits[:, :, query, :].log_softmax(dim=-1)
        outputs.append(logp.cpu().numpy())
    return np.concatenate(outputs, axis=0)


def block_scores(dependency: np.ndarray, n: int = 6) -> np.ndarray:
    length = dependency.shape[0]
    scores = []
    for start in range(length - n + 1):
        sub = dependency[start : start + n, start : start + n]
        off = sub[~np.eye(n, dtype=bool)]
        off = off[np.isfinite(off)]
        scores.append(np.percentile(off, 25) if len(off) else np.nan)
    return np.array(scores)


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
    parser.add_argument("--motif-ids", default="MA0035.5,MA0158.2,MA0098.4,MA0143.5")
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--slow-map", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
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
    motifs = [matrices[m] for m in args.motif_ids.split(",") if m in matrices]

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
        raise SystemExit("element not found")
    matrix = block_matrix(block, species, tokenizer)
    if matrix is None:
        raise SystemExit("no matrix")
    window = matrix[: args.window]
    if (window[:, query] == GAP).any():
        found = None
        for start in range(0, matrix.shape[0] - args.window + 1):
            candidate = matrix[start : start + args.window]
            if (candidate[:, query] != GAP).all():
                found = candidate
                break
        if found is None:
            raise SystemExit("no gap-free window")
        window = found

    ref_ids = window[:, query].copy()
    print("fast reference forward", flush=True)
    ref_probs = forward_all(model, [window], query, pairwise, torch.device(args.device), args.batch_size)[0]

    dependency = np.full((args.window, args.window), np.nan, dtype=np.float32)
    for query_position in range(args.window):
        reference_base = int(ref_ids[query_position])
        probes = []
        for base_id in range(1, 5):
            if base_id == reference_base:
                continue
            probe = window.copy()
            probe[query_position, query] = base_id
            probes.append(probe)
        logps = forward_all(model, probes, query, pairwise, torch.device(args.device), args.batch_size)
        for row in logps:
            log_odds = row - ref_probs
            dependency[query_position] = np.max(np.abs(log_odds), axis=-1)
        if (query_position + 1) % 16 == 0:
            print(f"  query {query_position + 1}/{args.window}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "dependency_fast.npy", dependency)

    sequence = window[:, query]
    motif_hits = []
    for motif in motifs:
        prob = pfm_to_prob(motif["pfm"])
        hit = scan_pwm(sequence, prob, background=0.25)
        if hit and hit[2] >= 2.0:
            motif_hits.append({"name": motif["name"], "start": hit[0], "stop": hit[0] + prob.shape[1], "score": hit[2]})
    with (args.out_dir / "meta.json").open("w") as handle:
        json.dump({
            "chrom": args.chrom, "start": args.start, "end": args.end,
            "query_species": args.query_species, "hits": motif_hits,
        }, handle, indent=2)
    if args.slow_map is None or not args.slow_map.is_file():
        print("no slow map; fast map and meta written")
        return

    slow = np.load(args.slow_map)
    if slow.shape != dependency.shape:
        raise SystemExit(f"shape mismatch slow={slow.shape} fast={dependency.shape}")
    mask = np.isfinite(slow) & np.isfinite(dependency) & ~np.eye(args.window, dtype=bool)
    x = slow[mask]
    y = dependency[mask]
    pearson = float(np.corrcoef(x, y)[0, 1])
    spearman = float(pd.Series(x).rank().corr(pd.Series(y).rank()))

    slow_block = block_scores(slow)
    fast_block = block_scores(dependency)
    stats = {
        "pearson": pearson,
        "spearman": spearman,
        "slow_mean": float(np.nanmean(slow)),
        "fast_mean": float(np.nanmean(dependency)),
        "slow_block_mean": float(np.nanmean(slow_block)),
        "fast_block_mean": float(np.nanmean(fast_block)),
        "motif_hits": motif_hits,
        "motif_block": [],
    }
    for hit in motif_hits:
        a, b = hit["start"], hit["stop"]
        slow_values = slow_block[max(0, a - 5) : min(len(slow_block), b)]
        fast_values = fast_block[max(0, a - 5) : min(len(fast_block), b)]
        stats["motif_block"].append({
            "name": hit["name"], "start": a, "stop": b,
            "slow": float(np.nanmean(slow_values)) if len(slow_values) else None,
            "fast": float(np.nanmean(fast_values)) if len(fast_values) else None,
        })
    with (args.out_dir / "fast_vs_slow.json").open("w") as handle:
        json.dump(stats, handle, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    vmax = max(float(np.nanmax(slow)), float(np.nanmax(dependency)))
    im0 = axes[0].imshow(slow, cmap="magma", aspect="auto", vmin=0, vmax=vmax)
    axes[0].set_title("slow: per-target mask")
    im1 = axes[1].imshow(dependency, cmap="magma", aspect="auto", vmin=0, vmax=vmax)
    axes[1].set_title("fast: one forward per query substitution")
    axes[2].scatter(x[::50], y[::50], s=4, alpha=0.3)
    axes[2].set_xlabel("slow dependency")
    axes[2].set_ylabel("fast dependency")
    axes[2].set_title(f"Pearson={pearson:.2f}, Spearman={spearman:.2f}")
    for ax in axes[:2]:
        for hit in motif_hits:
            ax.add_patch(plt.Rectangle((hit["start"] - 0.5, hit["start"] - 0.5),
                                       hit["stop"] - hit["start"], hit["stop"] - hit["start"],
                                       fill=False, edgecolor="cyan", linewidth=1.0))
        ax.set_xlabel("target")
        ax.set_ylabel("query")
    fig.colorbar(im1, ax=axes[1], label="max |log-odds|", fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(args.out_dir / "fast_vs_slow.png", dpi=200)
    plt.close(fig)

    print(json.dumps(stats, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()

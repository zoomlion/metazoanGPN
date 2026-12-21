"""Categorical-Jacobian nucleotide dependency map for the Axial-MSA model.

For a real CNE window and a real PWM hit, compute how substituting the query
species base at position i changes the model's predicted probabilities at a
target position j (target masked in every species).  Dependency[i, j] is the
maximum absolute log-odds change over the 3 alternative query bases and 4
target bases, following the nucleotide-dependency method of Tomaz da Silva
et al. (Nat Genet 2025).

Example:
    PYTHONPATH=src:repo/src python scripts/nucleotide_dependency.py \
      --model outputs/axial-gnatho/model.pt \
      --elements data-root/raw/Gnathostomata_genome \
      --species-order data-root/raw/Gnathostomata_genome/species.txt \
      --phylo data-root/prepared-phylo-dist/Gnathostomata_genome_order \
      --vertebrates benchmark/data/motifs/JASPAR2024_vertebrates.jaspar \
      --plants benchmark/data/motifs/JASPAR2024_plants.jaspar \
      --motif-id MA0035.5 --half-context 12 \
      --out-dir benchmark/results/tfbs/nucleotide_dependency
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from gpn.data import Tokenizer
from metazoangpn.models.axial import GAP, MASK_ID, AxialMSA

from tfbs_benchmark_pwm import (
    BASES,
    block_matrix,
    choose_window,
    parse_jaspar,
    pfm_to_prob,
    tokenize,
)
from tfbs_perturbation import scan_pwm


def forward_probs(
    model: AxialMSA,
    probes: list[np.ndarray],
    target: int,
    query: int,
    pairwise: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for offset in range(0, len(probes), batch_size):
        chunk = probes[offset : offset + batch_size]
        tokens = torch.from_numpy(np.stack(chunk)).to(device)
        present = (tokens != GAP).any(dim=1)
        with torch.no_grad():
            logits = model(tokens, pairwise, present, dist_scale=None)
            logp = logits[:, target, query, :].log_softmax(dim=-1)
        outputs.append(logp.cpu().numpy())
    return np.concatenate(outputs, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--species-order", type=Path, required=True)
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--vertebrates", type=Path, required=True)
    parser.add_argument("--plants", type=Path, required=True)
    parser.add_argument("--motif-id", default="MA0035.5")
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--half-context", type=int, default=12)
    parser.add_argument("--block-index", type=int, default=None)
    parser.add_argument("--max-blocks", type=int, default=50)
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
    if args.motif_id not in matrices:
        raise SystemExit(f"motif {args.motif_id} not found")
    motif = matrices[args.motif_id]
    prob = pfm_to_prob(motif["pfm"])
    motif_length = prob.shape[1]

    from metazoangpn.evaluation.vep import load_index, parse_block

    index = load_index(args.elements / "elements.tsv")
    fasta = args.elements / "element_cne_genome.fas"
    windows: list[np.ndarray] = []
    for chrom, intervals in index.items():
        for start0, end0, offset, nbytes in intervals:
            block = parse_block(fasta, offset, nbytes)
            matrix = block_matrix(block, species, tokenizer)
            if matrix is None:
                continue
            window = choose_window(matrix, query, args.window)
            if window is None:
                continue
            windows.append(window)
            if len(windows) >= args.max_blocks:
                break
        if len(windows) >= args.max_blocks:
            break
    if not windows:
        raise SystemExit("no usable windows")

    if args.block_index is not None:
        block_id = args.block_index
        window = windows[block_id]
        hit = scan_pwm(window[:, query], prob, background=0.25)
        if hit is None:
            raise SystemExit(f"no {motif['name']} hit in block {block_id}")
    else:
        block_id = None
        window = None
        hit = None
        for index_id, candidate in enumerate(windows):
            candidate_hit = scan_pwm(candidate[:, query], prob, background=0.25)
            if candidate_hit and candidate_hit[2] >= args.pwm_threshold:
                block_id, window, hit = index_id, candidate, candidate_hit
                break
        if hit is None:
            raise SystemExit(f"no {motif['name']} hit above threshold")
    start, strand, score = hit
    stop = start + motif_length
    region_start = max(0, start - args.half_context)
    region_stop = min(args.window, stop + args.half_context)
    region = list(range(region_start, region_stop))
    print(f"block={block_id} motif={motif['name']} start={start} stop={stop} strand={strand} score={score:.2f}", flush=True)
    print(f"region={region_start}-{region_stop} ({len(region)} positions)", flush=True)

    ref_ids = window[:, query].copy()
    dependency = np.full((len(region), len(region)), np.nan, dtype=np.float32)

    for target_index, target in enumerate(region):
        # reference: target masked in every species, query unchanged
        base_probe = window.copy()
        base_probe[target, :] = MASK_ID
        ref_probs = forward_probs(model, [base_probe], target, query, pairwise, torch.device(args.device))[0]

        probes: list[np.ndarray] = []
        meta: list[tuple[int, int]] = []
        for query_index, query_position in enumerate(region):
            if query_position == target:
                continue
            reference_base = int(ref_ids[query_position])
            for base_id in range(1, 5):
                if base_id == reference_base:
                    continue
                probe = base_probe.copy()
                probe[query_position, query] = base_id
                probes.append(probe)
                meta.append((query_index, base_id))
        probs = forward_probs(model, probes, target, query, pairwise, torch.device(args.device))
        for (query_index, base_id), row in zip(meta, probs):
            log_odds = row - ref_probs
            dependency[query_index, target_index] = float(np.max(np.abs(log_odds)))
        print(f"  target {target_index + 1}/{len(region)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "dependency.npy", dependency)
    with (args.out_dir / "meta.json").open("w") as handle:
        json.dump({
            "block": block_id, "motif_id": args.motif_id, "motif_name": motif["name"],
            "motif_start": start, "motif_stop": stop, "strand": strand, "pwm_score": score,
            "region": [region_start, region_stop], "query_species": args.query_species,
        }, handle, indent=2)

    sequence = "".join(tokenizer.vocab[int(x)] if int(x) in range(len(tokenizer.vocab)) else "N" for x in ref_ids[region])
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    im = ax.imshow(dependency, cmap="magma", aspect="auto")
    ax.set_xlabel("target position")
    ax.set_ylabel("query position")
    ticks = list(range(0, len(region), max(1, len(region) // 10)))
    ax.set_xticks(ticks)
    ax.set_xticklabels([region[i] for i in ticks], fontsize=7)
    ax.set_yticks(ticks)
    ax.set_yticklabels([region[i] for i in ticks], fontsize=7)
    motif_box_start = start - region_start
    motif_box_stop = stop - region_start
    for axis in (ax.xaxis, ax.yaxis):
        pass
    ax.axvspan(motif_box_start - 0.5, motif_box_stop - 0.5, color="cyan", alpha=0.12)
    ax.axhspan(motif_box_start - 0.5, motif_box_stop - 0.5, color="cyan", alpha=0.12)
    ax.set_title(f"{motif['name']} dependency map (query species)\nblock {block_id}, motif {start}-{stop}, query={args.query_species}", fontsize=9)
    fig.colorbar(im, ax=ax, label="max |log-odds|")
    fig.tight_layout()
    fig.savefig(args.out_dir / "dependency_map.png", dpi=220)
    plt.close(fig)

    # sequence track figure
    fig, ax = plt.subplots(figsize=(10, 1.4))
    ax.imshow(np.arange(len(region))[None, :], aspect="auto", cmap="Greys", alpha=0.15)
    ax.set_yticks([])
    ax.set_xticks(range(len(region)))
    ax.set_xticklabels(list(sequence), fontsize=8)
    ax.set_xlabel(f"query sequence ({region_start}-{region_stop})")
    ax.set_title(f"{motif['name']} motif {start}-{stop} (cyan)")
    ax.axvspan(motif_box_start - 0.5, motif_box_stop - 0.5, color="cyan", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.out_dir / "sequence_track.png", dpi=220)
    plt.close(fig)
    print(f"wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

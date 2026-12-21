"""Fast real-instance TFBS perturbation assay.

For each high-confidence PWM hit in a real CNE MSA window:
  * keep the natural position and flanks;
  * replace the motif in every species row with the real instance or a
    column-shuffled-PWM sample;
  * mask the flanking bases and read the model's conditional log-probability
    of the *true* flanks (flank readout), plus an auxiliary motif readout.

Flank readout measures whether the motif helps predict the surrounding
grammar, rather than whether the motif itself looks natural.

Example:
    PYTHONPATH=src:repo/src python scripts/tfbs_perturbation.py \
      --model outputs/axial-gnatho/model.pt \
      --elements data-root/raw/Gnathostomata_genome \
      --species-order data-root/raw/Gnathostomata_genome/species.txt \
      --phylo data-root/prepared-phylo-dist/Gnathostomata_genome_order \
      --vertebrates benchmark/data/motifs/JASPAR2024_vertebrates.jaspar \
      --plants benchmark/data/motifs/JASPAR2024_plants.jaspar \
      --max-blocks 20 --out-dir benchmark/results/tfbs/perturbation
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gpn.data import Tokenizer
from metazoangpn.models.axial import GAP, AxialMSA

from tfbs_benchmark_pwm import (
    BASES,
    block_matrix,
    choose_window,
    parse_jaspar,
    pfm_to_prob,
    sample_instance,
    score_batch,
    shuffle_columns,
    tokenize,
)

# fast first-round motif set: 8 real + 2 random negative controls
MOTIFS = [
    ("MA0158.2", "animal", "HOXA5"),
    ("MA0035.5", "animal", "GATA1"),
    ("MA0143.5", "animal", "SOX2"),
    ("MA0139.2", "animal", "CTCF"),
    ("MA0935.1", "plant", "NAC025"),
    ("MA0588.2", "plant", "TGA1"),
    ("MA0574.1", "plant", "MYB15"),
    ("MA0636.1", "shared", "BHLHE41"),
]

COMPLEMENT = {1: 4, 2: 3, 3: 2, 4: 1, 0: 0, 5: 5}


def revcomp_ids(ids: np.ndarray) -> np.ndarray:
    return np.array([COMPLEMENT[int(x)] for x in ids[::-1]], dtype=np.int64)


def scan_pwm(seq: np.ndarray, prob: np.ndarray, background: float = 0.25) -> tuple[int, str, float] | None:
    """Return (start, strand, score) for the best PWM hit on either strand."""
    length = prob.shape[1]
    if len(seq) < length:
        return None
    candidates: list[tuple[int, str, float]] = []
    for strand, oriented in (("+", seq), ("-", revcomp_ids(seq))):
        for start in range(0, len(oriented) - length + 1):
            segment = oriented[start : start + length]
            if (segment == GAP).any() or (segment == 5).any():
                continue
            score = 0.0
            for j, token in enumerate(segment):
                score += float(np.log(prob[int(token) - 1, j] / background))
            candidates.append((start, strand, score))
    if not candidates:
        return None
    best = max(candidates, key=lambda item: item[2])
    # convert reverse-strand start back to forward coordinates
    start, strand, score = best
    if strand == "-":
        start = len(seq) - (start + length)
    return start, strand, score


def build_probe(window: np.ndarray, start: int, ids: np.ndarray, mask_positions: list[int]) -> np.ndarray:
    probe = window.copy()
    stop = start + len(ids)
    probe[start:stop, :] = ids[:, None]
    for position in mask_positions:
        probe[position, :] = 5  # MASK_ID
    return probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--species-order", type=Path, required=True)
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--vertebrates", type=Path, required=True)
    parser.add_argument("--plants", type=Path, required=True)
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--max-blocks", type=int, default=20)
    parser.add_argument("--flank", type=int, default=8)
    parser.add_argument("--pwm-threshold", type=float, default=5.0)
    parser.add_argument("--n-nulls", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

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

    motifs = []
    for matrix_id, group, name in MOTIFS:
        if matrix_id not in matrices:
            continue
        prob = pfm_to_prob(matrices[matrix_id]["pfm"])
        motifs.append({"matrix_id": matrix_id, "group": group, "name": name, "prob": prob})
    # random-PWM negative controls
    for index in range(2):
        length = 8
        prob = np.array([[rng.random() for _ in range(length)] for _ in range(4)])
        prob /= prob.sum(axis=0, keepdims=True)
        motifs.append({"matrix_id": f"NEG_RANDOM_{index}", "group": "negative", "name": f"random{index}", "prob": prob})

    if args.num_shards > 1:
        motifs = [m for i, m in enumerate(motifs) if i % args.num_shards == args.shard_index]
        print(f"shard {args.shard_index}/{args.num_shards}: {len(motifs)} motifs", flush=True)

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
    print(f"blocks={len(windows)} motifs={len(motifs)}", flush=True)

    probes: list[np.ndarray] = []
    meta: list[dict] = []
    for block_id, window in enumerate(windows):
        seq = window[:, query]
        for motif in motifs:
            hit = scan_pwm(seq, motif["prob"], background=0.25)
            if hit is None or hit[2] < args.pwm_threshold:
                continue
            start, strand, score = hit
            length = motif["prob"].shape[1]
            stop = start + length
            flank_positions = list(range(max(0, start - args.flank), start)) + list(
                range(stop, min(args.window, stop + args.flank))
            )
            if not flank_positions or (window[flank_positions, query] == GAP).any():
                continue
            real_ids = window[start:stop, query].copy()
            flank_ids = [int(x) for x in window[flank_positions, query]]
            nulls = []
            for _ in range(args.n_nulls):
                null_seq = sample_instance(shuffle_columns(motif["prob"], rng), rng)
                null_ids = tokenize(null_seq, tokenizer)
                if strand == "-":
                    null_ids = revcomp_ids(null_ids)
                nulls.append(null_ids)

            # flank readout: motif visible, flanks masked
            probes.append(build_probe(window, start, real_ids, flank_positions))
            meta.append({**motif, "block": block_id, "start": start, "strand": strand,
                         "pwm_score": score, "kind": "flank_real", "positions": flank_positions,
                         "label_ids": flank_ids})
            for null_index, null_ids in enumerate(nulls):
                probes.append(build_probe(window, start, null_ids, flank_positions))
                meta.append({**motif, "block": block_id, "start": start, "strand": strand,
                             "pwm_score": score, "kind": f"flank_null{null_index}", "positions": flank_positions,
                             "label_ids": flank_ids})

            # motif readout: motif masked
            motif_positions = list(range(start, stop))
            probes.append(build_probe(window, start, real_ids, motif_positions))
            meta.append({**motif, "block": block_id, "start": start, "strand": strand,
                         "pwm_score": score, "kind": "motif_real", "positions": motif_positions,
                         "label_ids": [int(x) for x in real_ids]})
            for null_index, null_ids in enumerate(nulls):
                probes.append(build_probe(window, start, null_ids, motif_positions))
                meta.append({**motif, "block": block_id, "start": start, "strand": strand,
                             "pwm_score": score, "kind": f"motif_null{null_index}", "positions": motif_positions,
                             "label_ids": [int(x) for x in null_ids]})

    if not probes:
        raise SystemExit("no PWM hits above threshold; lower --pwm-threshold")

    scores: list[float] = []
    for offset in range(0, len(probes), args.batch_size):
        chunk = probes[offset : offset + args.batch_size]
        chunk_meta = meta[offset : offset + args.batch_size]
        scores.extend(
            score_batch(
                model,
                chunk,
                [item["positions"] for item in chunk_meta],
                [item["label_ids"] for item in chunk_meta],
                query,
                pairwise,
                torch.device(args.device),
            )
        )

    records: list[dict] = []
    by_key: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for item, score in zip(meta, scores):
        key = (item["matrix_id"], item["name"], item["group"], item["block"], item["start"])
        by_key[key][item["kind"]].append(score)
    for (matrix_id, name, group, block, start), values in by_key.items():
        if "flank_real" not in values or not any(k.startswith("flank_null") for k in values):
            continue
        flank_real = float(np.mean(values["flank_real"]))
        flank_null = float(np.mean([np.mean(v) for k, v in values.items() if k.startswith("flank_null")]))
        motif_real = float(np.mean(values.get("motif_real", [np.nan])))
        motif_null = float(np.mean([np.mean(v) for k, v in values.items() if k.startswith("motif_null")]))
        records.append({
            "matrix_id": matrix_id, "name": name, "group": group, "block": block, "start": start,
            "flank_real": flank_real, "flank_null": flank_null, "delta_flank": flank_real - flank_null,
            "motif_real": motif_real, "motif_null": motif_null, "delta_motif": motif_real - motif_null,
        })

    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        raise SystemExit("no paired records")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out_dir / "tfbs_perturbation.parquet", index=False)

    summary = (
        frame.groupby(["group", "name", "matrix_id"], as_index=False)
        .agg(
            n=("delta_flank", "size"),
            flank_mean=("delta_flank", "mean"),
            flank_median=("delta_flank", "median"),
            flank_sd=("delta_flank", "std"),
            motif_mean=("delta_motif", "mean"),
            motif_median=("delta_motif", "median"),
        )
        .sort_values(["group", "flank_mean"], ascending=[True, False])
    )
    summary.to_csv(args.out_dir / "tfbs_perturbation_summary.csv", index=False)
    with (args.out_dir / "tfbs_perturbation_summary.json").open("w") as handle:
        json.dump(summary.to_dict(orient="records"), handle, indent=2)

    print(summary.to_string(index=False))
    print(f"\nwrote {args.out_dir}")


if __name__ == "__main__":
    main()

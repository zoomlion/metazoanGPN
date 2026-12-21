"""Zero-training TFBS insertion benchmark for the Axial-MSA model.

Insert known animal / plant / shared TFBS consensus motifs into real CNE MSA
blocks, mask the motif columns in every species, and read the model's
per-base conditional log-probability for the query species.  Compare against
dinucleotide-preserving shuffled motifs (Delta).  This is a specificity
sanity check, not a genome-wide TFBS annotation.

Mask modes:
  center       - mask only the motif centre (fast, single base)
  per_position - mask one motif position at a time and sum (pseudo-likelihood)
  whole        - mask the entire motif (diagnostic; removes motif context)

Example:
    PYTHONPATH=src:repo/src python scripts/tfbs_benchmark.py \
      --model outputs/axial-gnatho/model.pt \
      --elements data-root/raw/Gnathostomata_genome \
      --species-order data-root/raw/Gnathostomata_genome/species.txt \
      --phylo data-root/prepared-phylo-dist/Gnathostomata_genome_order \
      --query-species Homo_sapiens \
      --mask-mode per_position \
      --out-dir benchmark/results/tfbs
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
from metazoangpn.evaluation.vep import load_index, parse_block
from metazoangpn.models.axial import GAP, MASK_ID, AxialMSA

# ---------------------------------------------------------------------------
# motif library (consensus sequences, ACGT only)
# ---------------------------------------------------------------------------
MOTIFS = [
    # animal-specific
    ("CTCF", "animal", "CTCF", "CCCTCACAGGGGGCGCT"),
    ("HOX", "animal", "homeodomain", "TAATCC"),
    ("AP1", "animal", "bZIP/AP1", "TGACTCA"),
    ("ETS", "animal", "ETS", "ACCGGAAGT"),
    ("GATA", "animal", "GATA", "AGATAA"),
    ("NR", "animal", "nuclear_receptor", "AGAACA"),
    # plant-specific
    ("MADS", "plant", "MADS", "CCAAAAAAGG"),
    ("WRKY", "plant", "WRKY", "TTGACC"),
    ("MYB", "plant", "MYB", "CAACGG"),
    ("AP2", "plant", "AP2/ERF", "GCCGCC"),
    ("TCP", "plant", "TCP", "GGGCCC"),
    # shared / ancient
    ("bHLH", "shared", "bHLH", "CACGTG"),
    ("bZIP", "shared", "bZIP", "TGACGTCA"),
    ("HOMEODOMAIN", "shared", "homeodomain", "TAATTA"),
    ("MYB_SHARED", "shared", "MYB", "TAACGG"),
    # negative controls (not real TFBS)
    ("NEG_POLYA", "negative", "polyA", "AAAAAA"),
    ("NEG_POLYT", "negative", "polyT", "TTTTTT"),
    ("NEG_GC", "negative", "GC", "GCGCGC"),
    ("NEG_AT", "negative", "AT", "ATATAT"),
]


def dinuc_shuffle(seq: str, rng: random.Random) -> str:
    """Altschul-Erickson dinucleotide-preserving shuffle (Eulerian path)."""
    if len(seq) < 3:
        chars = list(seq)
        rng.shuffle(chars)
        return "".join(chars)
    edges: dict[str, list[str]] = defaultdict(list)
    for a, b in zip(seq, seq[1:]):
        edges[a].append(b)
    for a in edges:
        rng.shuffle(edges[a])
    stack = [seq[0]]
    circuit: list[str] = []
    while stack:
        v = stack[-1]
        if edges.get(v):
            stack.append(edges[v].pop())
        else:
            circuit.append(stack.pop())
    return "".join(reversed(circuit))


def tokenize(seq: str, tokenizer: Tokenizer) -> np.ndarray:
    return np.asarray(
        tokenizer(np.frombuffer(seq.upper().encode("ascii"), dtype="S1")),
        dtype=np.int64,
    )


def block_matrix(block: dict[str, str], species: list[str], tokenizer: Tokenizer) -> np.ndarray | None:
    length = max((len(seq) for seq in block.values()), default=0)
    if length == 0:
        return None
    species_index = {name: i for i, name in enumerate(species)}
    matrix = np.full((length, len(species)), GAP, dtype=np.int64)
    for name, seq in block.items():
        position = species_index.get(name)
        if position is None:
            continue
        ids = tokenize(seq, tokenizer)
        if len(ids) != length:
            continue
        matrix[:, position] = ids
    return matrix


def choose_window(matrix: np.ndarray, query: int, window: int) -> np.ndarray | None:
    length = matrix.shape[0]
    if length < window:
        return None
    candidates = [max(0, (length - window) // 2)]
    candidates += list(range(0, length - window + 1, max(1, window // 4)))
    for start in candidates:
        win = matrix[start : start + window]
        if (win[:, query] != GAP).all():
            return win
    return None


def make_probe(
    window: np.ndarray,
    motif_ids: np.ndarray,
    start: int,
    mask_positions: list[int],
) -> np.ndarray:
    probe = window.copy()
    stop = start + len(motif_ids)
    probe[start:stop, :] = motif_ids[:, None]
    for position in mask_positions:
        probe[position, :] = MASK_ID
    return probe


def mask_layout(motif_length: int, start: int, mode: str) -> tuple[list[int], list[int]]:
    """Return (masked positions, label offsets into the motif) for center/whole."""
    if mode == "whole":
        return list(range(start, start + motif_length)), list(range(motif_length))
    if mode == "center":
        center = motif_length // 2
        return [start + center], [center]
    raise ValueError(f"mask_layout does not handle mode: {mode}")


def score_batch(
    model: AxialMSA,
    probes: list[np.ndarray],
    positions: list[list[int]],
    label_ids: list[list[int]],
    query: int,
    pairwise: torch.Tensor,
    device: torch.device,
) -> list[float]:
    tokens = torch.from_numpy(np.stack(probes)).to(device)
    present = (tokens != GAP).any(dim=1)
    with torch.no_grad():
        logits = model(tokens, pairwise, present, dist_scale=None)
        logp = logits.log_softmax(dim=-1)
    scores: list[float] = []
    for row, (rows, ids) in enumerate(zip(positions, label_ids)):
        values = [logp[row, pos, query, int(tid)] for pos, tid in zip(rows, ids)]
        scores.append(float(torch.stack(values).sum().item()))
    return scores


def add_probe(
    probes: list[np.ndarray],
    meta: list[dict],
    window: np.ndarray,
    motif_ids: np.ndarray,
    start: int,
    mask_positions: list[int],
    label_ids: list[int],
    name: str,
    group: str,
    family: str,
    kind: str,
) -> None:
    probes.append(make_probe(window, motif_ids, start, mask_positions))
    meta.append(
        {
            "motif": name,
            "group": group,
            "family": family,
            "kind": kind,
            "positions": mask_positions,
            "label_ids": label_ids,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--species-order", type=Path, required=True)
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument(
        "--mask-mode",
        choices=["center", "whole", "per_position"],
        default="per_position",
        help="per_position = masked-LM pseudo-likelihood (recommended)",
    )
    parser.add_argument("--max-blocks", type=int, default=20)
    parser.add_argument("--n-shuffles", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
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
    pairwise = torch.tensor(
        np.load(args.phylo / "pairwise.npy"), dtype=torch.float32, device=args.device
    )

    model = AxialMSA(
        len(species), args.window,
        dim=512, heads=8, layers=8, ffn=2048,
    )
    state = torch.load(args.model, map_location="cpu")
    if all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    model.load_state_dict(state)
    model.eval().to(args.device)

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
        raise SystemExit("no usable MSA windows found")

    records: list[dict] = []
    for block_id, window in enumerate(windows):
        probes: list[np.ndarray] = []
        probe_meta: list[dict] = []
        for name, group, family, seq in MOTIFS:
            motif_ids = tokenize(seq, tokenizer)
            if len(motif_ids) > args.window // 2:
                continue
            start = args.window // 2 - len(motif_ids) // 2

            if args.mask_mode == "per_position":
                for position_index in range(len(motif_ids)):
                    add_probe(
                        probes, probe_meta, window, motif_ids, start,
                        [start + position_index], [int(motif_ids[position_index])],
                        name, group, family, "motif",
                    )
                for shuffle_id in range(args.n_shuffles):
                    shuffled_ids = tokenize(dinuc_shuffle(seq, rng), tokenizer)
                    for position_index in range(len(shuffled_ids)):
                        add_probe(
                            probes, probe_meta, window, shuffled_ids, start,
                            [start + position_index], [int(shuffled_ids[position_index])],
                            name, group, family, f"shuffle{shuffle_id}",
                        )
            else:
                mask_positions, label_offsets = mask_layout(len(motif_ids), start, args.mask_mode)
                add_probe(
                    probes, probe_meta, window, motif_ids, start,
                    mask_positions, [int(motif_ids[i]) for i in label_offsets],
                    name, group, family, "motif",
                )
                for shuffle_id in range(args.n_shuffles):
                    shuffled_ids = tokenize(dinuc_shuffle(seq, rng), tokenizer)
                    add_probe(
                        probes, probe_meta, window, shuffled_ids, start,
                        mask_positions, [int(shuffled_ids[i]) for i in label_offsets],
                        name, group, family, f"shuffle{shuffle_id}",
                    )

        scores: list[float] = []
        for offset in range(0, len(probes), args.batch_size):
            chunk = probes[offset : offset + args.batch_size]
            chunk_meta = probe_meta[offset : offset + args.batch_size]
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

        motif_scores: dict[str, float] = defaultdict(float)
        shuffle_scores: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for item, score in zip(probe_meta, scores):
            if item["kind"] == "motif":
                motif_scores[item["motif"]] += score
            else:
                shuffle_scores[item["motif"]][item["kind"]] += score

        for name, group, family, seq in MOTIFS:
            if name not in motif_scores or not shuffle_scores.get(name):
                continue
            shuffled_mean = float(np.mean(list(shuffle_scores[name].values())))
            records.append(
                {
                    "block": block_id,
                    "motif": name,
                    "group": group,
                    "family": family,
                    "length": len(seq),
                    "mask_mode": args.mask_mode,
                    "score": motif_scores[name],
                    "shuffled_score": shuffled_mean,
                    "delta": motif_scores[name] - shuffled_mean,
                }
            )

    frame = pd.DataFrame.from_records(records)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out_dir / "animal_model_tfbs.parquet", index=False)

    summary = (
        frame.groupby(["group", "motif", "family"], as_index=False)
        .agg(
            n=("delta", "size"),
            mean_delta=("delta", "mean"),
            median_delta=("delta", "median"),
            sd_delta=("delta", "std"),
        )
        .sort_values(["group", "mean_delta"], ascending=[True, False])
    )
    summary.to_csv(args.out_dir / "tfbs_summary.csv", index=False)
    with (args.out_dir / "tfbs_summary.json").open("w") as handle:
        json.dump(summary.to_dict(orient="records"), handle, indent=2)

    print(summary.to_string(index=False))
    print(f"\nwrote {args.out_dir}")


if __name__ == "__main__":
    main()

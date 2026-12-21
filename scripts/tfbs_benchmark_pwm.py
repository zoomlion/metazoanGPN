"""PWM-based zero-training TFBS insertion benchmark.

Uses JASPAR PFMs (counts) instead of consensus strings.  For each matrix we
sample concrete instances, insert them into real CNE MSA windows, mask the
motif centre (or one position at a time), and compare the model's conditional
log-probability against dinucleotide-preserving shuffled instances.

This is a model-preference assay, not a TFBS affinity or in vivo annotation.

Example:
    PYTHONPATH=src:repo/src python scripts/tfbs_benchmark_pwm.py \
      --model outputs/axial-gnatho/model.pt \
      --elements data-root/raw/Gnathostomata_genome \
      --species-order data-root/raw/Gnathostomata_genome/species.txt \
      --phylo data-root/prepared-phylo-dist/Gnathostomata_genome_order \
      --vertebrates benchmark/data/motifs/JASPAR2024_vertebrates.jaspar \
      --plants benchmark/data/motifs/JASPAR2024_plants.jaspar \
      --modes center,per_position \
      --out-dir benchmark/results/tfbs/pwm
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gpn.data import Tokenizer
from metazoangpn.evaluation.vep import load_index, parse_block
from metazoangpn.models.axial import GAP, MASK_ID, AxialMSA

# (matrix_id, group, family)
SELECTED = [
    # animal-specific
    ("MA0139.2", "animal", "CTCF"),
    ("MA0035.5", "animal", "GATA1"),
    ("MA0098.4", "animal", "ETS1"),
    ("MA0113.4", "animal", "NR3C1"),
    ("MA0143.5", "animal", "SOX2"),
    ("MA0148.5", "animal", "FOXA1"),
    ("MA0079.5", "animal", "SP1"),
    ("MA0003.5", "animal", "TFAP2A"),
    ("MA0100.4", "animal", "MYB"),
    ("MA0158.2", "animal", "HOXA5"),
    # plant-specific
    ("MA0001.3", "plant", "AGL3/MADS"),
    ("MA0563.2", "plant", "SEP3/MADS"),
    ("MA0556.2", "plant", "AP3/MADS"),
    ("MA0589.2", "plant", "WRKY1"),
    ("MA0574.1", "plant", "MYB15"),
    ("MA1035.1", "plant", "TCP4"),
    ("MA0935.1", "plant", "NAC025"),
    ("MA0967.1", "plant", "bZIP60"),
    ("MA0588.2", "plant", "TGA1"),
    ("MA1051.1", "plant", "RAP2-3/AP2"),
    ("MA0110.4", "plant", "ATHB-5/homeodomain"),
    # shared / ancient
    ("MA0636.1", "shared", "BHLHE41"),
    ("MA0957.1", "shared", "BHLH3"),
]

BASES = "ACGT"


# ---------------------------------------------------------------------------
# JASPAR parsing and PWM sampling
# ---------------------------------------------------------------------------
def parse_jaspar(path: Path) -> dict[str, dict]:
    text = path.read_text(errors="replace").splitlines()
    matrices: dict[str, dict] = {}
    rows: dict[str, list[float]] = {}
    matrix_id = None
    name = ""
    for line in text:
        if line.startswith(">"):
            if matrix_id and len(rows) == 4 and len({len(v) for v in rows.values()}) == 1:
                matrices[matrix_id] = {"name": name, "pfm": rows}
            parts = line[1:].split("\t")
            matrix_id = parts[0].strip()
            name = parts[1].strip() if len(parts) > 1 else ""
            rows = {}
            continue
        match = re.match(r"([ACGT])\s*\[\s*([^\]]*)\]", line)
        if match and matrix_id:
            values = [float(x) for x in match.group(2).split() if x.strip()]
            rows[match.group(1)] = values
    if matrix_id and len(rows) == 4 and len({len(v) for v in rows.values()}) == 1:
        matrices[matrix_id] = {"name": name, "pfm": rows}
    return matrices


def pfm_to_prob(pfm: dict[str, list[float]], pseudocount: float = 0.5) -> np.ndarray:
    array = np.array([pfm[base] for base in BASES], dtype=np.float64)  # (4, L)
    array = array + pseudocount
    return array / array.sum(axis=0, keepdims=True)


def sample_instance(prob: np.ndarray, rng: random.Random) -> str:
    return "".join(rng.choices(BASES, weights=prob[:, i])[0] for i in range(prob.shape[1]))


def random_prob(length: int, rng: random.Random) -> np.ndarray:
    array = np.array([[rng.random() for _ in range(length)] for _ in range(4)])
    return array / array.sum(axis=0, keepdims=True)


def shuffle_columns(prob: np.ndarray, rng: random.Random) -> np.ndarray:
    columns = list(prob.T)
    rng.shuffle(columns)
    return np.array(columns).T


def dinuc_shuffle(seq: str, rng: random.Random) -> str:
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
        tokenizer(np.frombuffer(seq.upper().encode("ascii"), dtype="S1")), dtype=np.int64
    )


# ---------------------------------------------------------------------------
# MSA handling
# ---------------------------------------------------------------------------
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


def make_probe(window: np.ndarray, motif_ids: np.ndarray, start: int, mask_positions: list[int]) -> np.ndarray:
    probe = window.copy()
    probe[start : start + len(motif_ids), :] = motif_ids[:, None]
    for position in mask_positions:
        probe[position, :] = MASK_ID
    return probe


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


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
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
    parser.add_argument("--mosaic", choices=["center", "per_position"], default="center")  # unused; kept for CLI compat
    parser.add_argument("--modes", default="center,per_position")
    parser.add_argument("--max-blocks", type=int, default=50)
    parser.add_argument("--n-instances", type=int, default=5)
    parser.add_argument("--n-shuffles", type=int, default=3)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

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
    print(f"blocks={len(windows)} matrices={len(matrices)}", flush=True)

    # Build motif specs: selected JASPAR matrices + negative controls
    specs: list[dict] = []
    for matrix_id, group, family in SELECTED:
        if matrix_id not in matrices:
            print(f"WARNING: {matrix_id} not found; skipping", flush=True)
            continue
        entry = matrices[matrix_id]
        prob = pfm_to_prob(entry["pfm"])
        specs.append({
            "matrix_id": matrix_id, "name": entry["name"], "group": group,
            "family": family, "prob": prob, "length": prob.shape[1],
        })
    # negative controls: random PWMs define the null order-preference distribution
    for index, length in enumerate((6, 6, 8, 8, 10, 10, 12, 12, 6, 8)):
        specs.append({
            "matrix_id": f"NEG_RANDOM_{length}_{index}", "name": f"random{length}_{index}",
            "group": "negative", "family": "random",
            "prob": random_prob(length, rng), "length": length,
        })
    for name, seq in [("NEG_POLYA", "A" * 8), ("NEG_POLYT", "T" * 8)]:
        prob = np.zeros((4, len(seq)))
        prob[BASES.index(seq[0])] = 1.0
        specs.append({"matrix_id": name, "name": name.lower(), "group": "negative",
                      "family": "poly", "prob": prob, "length": len(seq)})

    if args.num_shards > 1:
        specs = [spec for index, spec in enumerate(specs) if index % args.num_shards == args.shard_index]
        print(f"shard {args.shard_index}/{args.num_shards}: {len(specs)} matrices", flush=True)

    records: list[dict] = []
    for block_id, window in enumerate(windows):
        probes: list[np.ndarray] = []
        probe_meta: list[dict] = []
        for spec in specs:
            if spec["length"] > args.window // 2:
                continue
            start = args.window // 2 - spec["length"] // 2
            instances = [sample_instance(spec["prob"], rng) for _ in range(args.n_instances)]
            for instance_id, instance in enumerate(instances):
                motif_ids = tokenize(instance, tokenizer)
                shuffles = [dinuc_shuffle(instance, rng) for _ in range(args.n_shuffles)]
                for mode in modes:
                    if mode == "center":
                        positions = [start + spec["length"] // 2]
                        label_ids = [int(motif_ids[spec["length"] // 2])]
                        probes.append(make_probe(window, motif_ids, start, positions))
                        probe_meta.append({
                            "matrix_id": spec["matrix_id"], "name": spec["name"], "group": spec["group"],
                            "family": spec["family"], "length": spec["length"], "block": block_id,
                            "instance": instance_id, "instance_seq": instance, "kind": "motif", "mode": mode,
                            "positions": positions, "label_ids": label_ids,
                        })
                        for shuffle_id, shuffled in enumerate(shuffles):
                            shuffled_ids = tokenize(shuffled, tokenizer)
                            probes.append(make_probe(window, shuffled_ids, start, positions))
                            probe_meta.append({
                                "matrix_id": spec["matrix_id"], "name": spec["name"], "group": spec["group"],
                                "family": spec["family"], "length": spec["length"], "block": block_id,
                                "instance": instance_id, "instance_seq": shuffled, "kind": f"shuffle{shuffle_id}",
                                "mode": mode, "positions": positions,
                                "label_ids": [int(shuffled_ids[spec["length"] // 2])],
                            })
                    elif mode == "per_position":
                        for position_index in range(spec["length"]):
                            positions = [start + position_index]
                            probes.append(make_probe(window, motif_ids, start, positions))
                            probe_meta.append({
                                "matrix_id": spec["matrix_id"], "name": spec["name"], "group": spec["group"],
                                "family": spec["family"], "length": spec["length"], "block": block_id,
                                "instance": instance_id, "instance_seq": instance, "kind": "motif", "mode": mode,
                                "positions": positions, "label_ids": [int(motif_ids[position_index])],
                            })
                        for shuffle_id, shuffled in enumerate(shuffles):
                            shuffled_ids = tokenize(shuffled, tokenizer)
                            for position_index in range(spec["length"]):
                                positions = [start + position_index]
                                probes.append(make_probe(window, shuffled_ids, start, positions))
                                probe_meta.append({
                                    "matrix_id": spec["matrix_id"], "name": spec["name"], "group": spec["group"],
                                    "family": spec["family"], "length": spec["length"], "block": block_id,
                                    "instance": instance_id, "instance_seq": shuffled, "kind": f"shuffle{shuffle_id}",
                                    "mode": mode, "positions": positions,
                                    "label_ids": [int(shuffled_ids[position_index])],
                                })

        scores: list[float] = []
        for offset in range(0, len(probes), args.batch_size):
            chunk = probes[offset : offset + args.batch_size]
            chunk_meta = probe_meta[offset : offset + args.batch_size]
            scores.extend(score_batch(
                model, chunk,
                [item["positions"] for item in chunk_meta],
                [item["label_ids"] for item in chunk_meta],
                query, pairwise, torch.device(args.device),
            ))
        for item, score in zip(probe_meta, scores):
            item["score"] = score
            scores_by_key = None  # placeholder

        # aggregate per (matrix, instance, mode): sum motif positions, mean shuffle totals
        motif_scores: dict[tuple, float] = defaultdict(float)
        shuffle_scores: dict[tuple, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        meta_by_key: dict[tuple, dict] = {}
        for item, score in zip(probe_meta, scores):
            key = (item["matrix_id"], item["instance"], item["mode"])
            meta_by_key[key] = item
            if item["kind"] == "motif":
                motif_scores[key] += score
            else:
                shuffle_scores[key][item["kind"]] += score
        for key, score in motif_scores.items():
            item = meta_by_key[key]
            shuffled_mean = float(np.mean(list(shuffle_scores[key].values())))
            records.append({
                "block": item["block"], "matrix_id": item["matrix_id"], "name": item["name"],
                "group": item["group"], "family": item["family"], "length": item["length"],
                "instance": item["instance"], "mode": item["mode"],
                "score": score, "shuffled_score": shuffled_mean, "delta": score - shuffled_mean,
            })

    frame = pd.DataFrame.from_records(records)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out_dir / "tfbs_pwm.parquet", index=False)

    summary = (
        frame.groupby(["mode", "group", "matrix_id", "name", "family"], as_index=False)
        .agg(n=("delta", "size"), mean_delta=("delta", "mean"), median_delta=("delta", "median"),
             sd_delta=("delta", "std"))
        .sort_values(["mode", "group", "mean_delta"], ascending=[True, True, False])
    )
    null_stats = (
        frame[frame.family == "random"]
        .groupby("mode")["delta"]
        .agg(["mean", "std"])
        .to_dict("index")
    )
    summary["z_score"] = [
        (row.mean_delta - null_stats[row.mode]["mean"]) / null_stats[row.mode]["std"]
        if row.mode in null_stats and null_stats[row.mode]["std"] > 0
        else np.nan
        for row in summary.itertuples()
    ]
    summary.to_csv(args.out_dir / "tfbs_pwm_summary.csv", index=False)
    with (args.out_dir / "tfbs_pwm_summary.json").open("w") as handle:
        json.dump(summary.to_dict(orient="records"), handle, indent=2)

    # bootstrap CI over blocks for each (mode, matrix)
    rng_np = np.random.default_rng(args.seed)
    boots = []
    for keys, group in frame.groupby(["mode", "matrix_id", "name", "group", "family"]):
        mode, matrix_id, name, group_name, family = keys
        block_means = group.groupby("block")["delta"].mean().values
        if len(block_means) == 0:
            continue
        draws = [rng_np.choice(block_means, size=len(block_means), replace=True).mean() for _ in range(1000)]
        boots.append({
            "mode": mode, "matrix_id": matrix_id, "name": name, "group": group_name, "family": family,
            "mean_delta": float(block_means.mean()),
            "ci_low": float(np.percentile(draws, 2.5)),
            "ci_high": float(np.percentile(draws, 97.5)),
            "n_blocks": int(len(block_means)),
        })
    pd.DataFrame(boots).to_csv(args.out_dir / "tfbs_pwm_bootstrap.csv", index=False)

    print(summary.to_string(index=False))
    print(f"\nwrote {args.out_dir}")


if __name__ == "__main__":
    main()

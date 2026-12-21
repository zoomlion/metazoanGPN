"""2x2 motif-context interaction pilot.

For a pair of paralogous TFs with similar PWMs (A, B), collect CNE contexts
where A or B is present, then test both motifs in both contexts:

             context A        context B
motif A      D(A|A)           D(A|B)
motif B      D(B|A)           D(B|B)

D = flank readout (motif visible, +-flank masked, true flank logP), minus a
column-shuffled-PWM null.  Interaction = [D(A|A)-D(B|A)] - [D(A|B)-D(B|B)].
A positive interaction means the model prefers each motif in its native
context (context-dependent motif discrimination).

Example:
    PYTHONPATH=src:repo/src python scripts/tfbs_context_interaction.py \
      --model outputs/axial-gnatho/model.pt \
      --elements data-root/raw/Gnathostomata_genome \
      --species-order data-root/raw/Gnathostomata_genome/species.txt \
      --phylo data-root/prepared-phylo-dist/Gnathostomata_genome_order \
      --vertebrates benchmark/data/motifs/JASPAR2024_vertebrates.jaspar \
      --plants benchmark/data/motifs/JASPAR2024_plants.jaspar \
      --max-blocks 100 --out-dir benchmark/results/tfbs/context_interaction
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
    block_matrix,
    choose_window,
    parse_jaspar,
    pfm_to_prob,
    sample_instance,
    score_batch,
    shuffle_columns,
    tokenize,
)
from tfbs_perturbation import revcomp_ids, scan_pwm

# paralog pairs with equal PWM length
PAIRS = [
    ("GATA1", "MA0035.5", "GATA2", "MA0036.4"),
    ("ETS1", "MA0098.4", "ETS2", "MA1484.2"),
    ("FOXA1", "MA0148.5", "FOXA2", "MA0047.4"),
]


def build_probe(window: np.ndarray, start: int, ids: np.ndarray, mask_positions: list[int]) -> np.ndarray:
    probe = window.copy()
    stop = start + len(ids)
    probe[start:stop, :] = ids[:, None]
    for position in mask_positions:
        probe[position, :] = 5
    return probe


def flank_positions(start: int, length: int, flank: int, window: int) -> list[int]:
    return list(range(max(0, start - flank), start)) + list(
        range(start + length, min(window, start + length + flank))
    )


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
    parser.add_argument("--max-blocks", type=int, default=100)
    parser.add_argument("--max-contexts", type=int, default=20)
    parser.add_argument("--flank", type=int, default=8)
    parser.add_argument("--pwm-threshold", type=float, default=2.0)
    parser.add_argument("--n-instances", type=int, default=3)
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

    pairs = []
    for name_a, id_a, name_b, id_b in PAIRS:
        if id_a in matrices and id_b in matrices:
            prob_a = pfm_to_prob(matrices[id_a]["pfm"])
            prob_b = pfm_to_prob(matrices[id_b]["pfm"])
            if prob_a.shape[1] != prob_b.shape[1]:
                print(f"skip {name_a}/{name_b}: unequal lengths", flush=True)
                continue
            pairs.append({"name_a": name_a, "id_a": id_a, "name_b": name_b, "id_b": id_b,
                          "prob_a": prob_a, "prob_b": prob_b})
    if args.num_shards > 1:
        pairs = [p for i, p in enumerate(pairs) if i % args.num_shards == args.shard_index]
    print(f"shard {args.shard_index}/{args.num_shards}: pairs={[p['name_a']+'/'+p['name_b'] for p in pairs]}", flush=True)
    if not pairs:
        raise SystemExit("no pairs for this shard")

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
    print(f"blocks={len(windows)} pairs={len(pairs)}", flush=True)

    records: list[dict] = []
    for pair in pairs:
        contexts: dict[str, list[tuple[int, int, str, float]]] = {"a": [], "b": []}
        for block_id, window in enumerate(windows):
            seq = window[:, query]
            hit_a = scan_pwm(seq, pair["prob_a"], background=0.25)
            hit_b = scan_pwm(seq, pair["prob_b"], background=0.25)
            if hit_a and hit_a[2] >= args.pwm_threshold:
                contexts["a"].append((block_id, hit_a[0], hit_a[1], hit_a[2]))
            if hit_b and hit_b[2] >= args.pwm_threshold:
                contexts["b"].append((block_id, hit_b[0], hit_b[1], hit_b[2]))
        for group in ("a", "b"):
            contexts[group] = sorted(contexts[group], key=lambda item: item[3], reverse=True)[: args.max_contexts]
        print(f"{pair['name_a']}/{pair['name_b']}: contexts A={len(contexts['a'])} B={len(contexts['b'])}", flush=True)

        probes: list[np.ndarray] = []
        meta: list[dict] = []
        for context_group in ("a", "b"):
            for block_id, start, strand, score in contexts[context_group]:
                window = windows[block_id]
                length = pair["prob_a"].shape[1]
                stop = start + length
                flanks = flank_positions(start, length, args.flank, args.window)
                if not flanks or (window[flanks, query] == GAP).any():
                    continue
                flank_ids = [int(x) for x in window[flanks, query]]
                for motif_key, name, prob in (
                    ("a", pair["name_a"], pair["prob_a"]),
                    ("b", pair["name_b"], pair["prob_b"]),
                ):
                    for instance_id in range(args.n_instances):
                        instance = sample_instance(prob, rng)
                        ids = tokenize(instance, tokenizer)
                        if strand == "-":
                            ids = revcomp_ids(ids)
                        probes.append(build_probe(window, start, ids, flanks))
                        meta.append({
                            "pair": f"{pair['name_a']}/{pair['name_b']}",
                            "context_group": context_group,
                            "block": block_id,
                            "start": start,
                            "strand": strand,
                            "motif": name,
                            "motif_key": motif_key,
                            "kind": "real",
                            "positions": flanks,
                            "label_ids": flank_ids,
                        })
                    for null_id in range(args.n_nulls):
                        null_seq = sample_instance(shuffle_columns(prob, rng), rng)
                        null_ids = tokenize(null_seq, tokenizer)
                        if strand == "-":
                            null_ids = revcomp_ids(null_ids)
                        probes.append(build_probe(window, start, null_ids, flanks))
                        meta.append({
                            "pair": f"{pair['name_a']}/{pair['name_b']}",
                            "context_group": context_group,
                            "block": block_id,
                            "start": start,
                            "strand": strand,
                            "motif": name,
                            "motif_key": motif_key,
                            "kind": "null",
                            "positions": flanks,
                            "label_ids": flank_ids,
                        })

        scores: list[float] = []
        for offset in range(0, len(probes), args.batch_size):
            chunk = probes[offset : offset + args.batch_size]
            chunk_meta = meta[offset : offset + args.batch_size]
            scores.extend(score_batch(
                model, chunk,
                [item["positions"] for item in chunk_meta],
                [item["label_ids"] for item in chunk_meta],
                query, pairwise, torch.device(args.device),
            ))

        by_cell: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for item, score in zip(meta, scores):
            key = (item["pair"], item["context_group"], item["block"], item["start"], item["motif_key"], item["motif"])
            by_cell[key][item["kind"]].append(score)
        for (pair_name, context_group, block_id, start, motif_key, motif), values in by_cell.items():
            if not values.get("real") or not values.get("null"):
                continue
            real_mean = float(np.mean(values["real"]))
            null_mean = float(np.mean(values["null"]))
            records.append({
                "pair": pair_name,
                "context_group": context_group,
                "block": block_id,
                "start": start,
                "motif": motif,
                "motif_key": motif_key,
                "flank_real": real_mean,
                "flank_null": null_mean,
                "delta_flank": real_mean - null_mean,
            })

    frame = pd.DataFrame.from_records(records)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out_dir / "tfbs_context_interaction.parquet", index=False)

    rows = []
    rng_np = np.random.default_rng(args.seed)
    for pair_name, pair_frame in frame.groupby("pair"):
        cell = pair_frame.groupby(["context_group", "motif_key"])["delta_flank"].mean().unstack("motif_key")
        cell = cell.reindex(index=["a", "b"], columns=["a", "b"])
        if cell.isna().any().any():
            print(f"skip {pair_name}: missing 2x2 cell", flush=True)
            continue
        # cell columns: a, b; rows: context a, b
        aa = float(cell.loc["a", "a"])
        ba = float(cell.loc["a", "b"])
        ab = float(cell.loc["b", "a"])
        bb = float(cell.loc["b", "b"])
        interaction = (aa - ba) - (ab - bb)
        # bootstrap over contexts (blocks), resampling context a and b separately
        ctx_a = pair_frame[pair_frame.context_group == "a"]
        ctx_b = pair_frame[pair_frame.context_group == "b"]
        blocks_a = sorted(ctx_a["block"].unique())
        blocks_b = sorted(ctx_b["block"].unique())
        boots = []
        for _ in range(2000):
            sample_a = rng_np.choice(blocks_a, size=len(blocks_a), replace=True) if blocks_a else []
            sample_b = rng_np.choice(blocks_b, size=len(blocks_b), replace=True) if blocks_b else []
            def cell_mean(frame, blocks, motif_key):
                values = []
                for block in blocks:
                    sub = frame[(frame.block == block) & (frame.motif_key == motif_key)]["delta_flank"]
                    if len(sub):
                        values.append(sub.mean())
                return float(np.mean(values)) if values else np.nan
            aa_b = cell_mean(ctx_a, sample_a, "a")
            ba_b = cell_mean(ctx_a, sample_a, "b")
            ab_b = cell_mean(ctx_b, sample_b, "a")
            bb_b = cell_mean(ctx_b, sample_b, "b")
            boots.append((aa_b - ba_b) - (ab_b - bb_b))
        rows.append({
            "pair": pair_name,
            "A_in_A": aa, "B_in_A": ba, "A_in_B": ab, "B_in_B": bb,
            "interaction": interaction,
            "ci_low": float(np.nanpercentile(boots, 2.5)),
            "ci_high": float(np.nanpercentile(boots, 97.5)),
            "n_blocks_A": len(blocks_a), "n_blocks_B": len(blocks_b),
        })
    summary = pd.DataFrame(rows).sort_values("interaction", ascending=False)
    summary.to_csv(args.out_dir / "tfbs_context_interaction_summary.csv", index=False)
    with (args.out_dir / "tfbs_context_interaction_summary.json").open("w") as handle:
        json.dump(summary.to_dict(orient="records"), handle, indent=2)
    print(summary.round(3).to_string(index=False))
    print(f"\nwrote {args.out_dir}")


if __name__ == "__main__":
    main()

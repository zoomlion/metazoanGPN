"""Batch fast dependency maps: TSS-proximal vs isolated vs shuffled CNEs.

For each selected CNE, compute the fast categorical-Jacobian map, then compare
the local 6-nt block score at PWM hits against the rest of the CNE.

Example:
    PYTHONPATH=src:repo/src python scripts/dependency_block_scan.py \
      --model outputs/axial-gnatho/model.pt \
      --elements data-root/raw/Gnathostomata_genome \
      --species-order data-root/raw/Gnathostomata_genome/species.txt \
      --phylo data-root/prepared-phylo-dist/Gnathostomata_genome_order \
      --vertebrates benchmark/data/motifs/JASPAR2024_vertebrates.jaspar \
      --plants benchmark/data/motifs/JASPAR2024_plants.jaspar \
      --tss /tmp/tss.tsv --candidates /tmp/tss_candidates.tsv \
      --n-per-group 10 --out-dir benchmark/results/tfbs/dependency_scan
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from gpn.data import Tokenizer
from metazoangpn.models.axial import GAP, AxialMSA

from tfbs_benchmark_pwm import block_matrix, dinuc_shuffle, parse_jaspar, pfm_to_prob, tokenize
from tfbs_perturbation import scan_pwm
from cne_dependency_fast import block_scores, forward_all

MOTIF_IDS = ["MA0035.5", "MA0158.2", "MA0098.4", "MA0143.5", "MA0060.4", "MA0024.3", "MA0079.5"]


def load_windows(path: Path, offset: int, nbytes: int, species: list[str], tokenizer, window: int, query: int):
    from metazoangpn.evaluation.vep import parse_block
    block = parse_block(path, offset, nbytes)
    matrix = block_matrix(block, species, tokenizer)
    if matrix is None or matrix.shape[0] < window:
        return None
    for start in range(0, matrix.shape[0] - window + 1):
        candidate = matrix[start : start + window]
        if (candidate[:, query] != GAP).all():
            return candidate
    return None


def nearest_tss(tss: dict[str, np.ndarray], chrom: str, mid: int) -> int | None:
    arr = tss.get(chrom)
    if arr is None or len(arr) == 0:
        return None
    i = np.searchsorted(arr, mid)
    candidates = [int(arr[j]) for j in (i - 1, i) if 0 <= j < len(arr)]
    return min(abs(x - mid) for x in candidates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--species-order", type=Path, required=True)
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--vertebrates", type=Path, required=True)
    parser.add_argument("--plants", type=Path, required=True)
    parser.add_argument("--tss", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--n-per-group", type=int, default=10)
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
    probs = {mid: pfm_to_prob(matrices[mid]["pfm"]) for mid in MOTIF_IDS if mid in matrices}

    tss: dict[str, np.ndarray] = {}
    tmp = defaultdict(list)
    for line in args.tss.read_text().splitlines():
        chrom, position = line.split("\t")
        tmp[chrom].append(int(position))
    for chrom, values in tmp.items():
        tss[chrom] = np.sort(np.array(values, dtype=np.int64))

    elements = pd.read_csv(args.elements / "elements.tsv", sep="\t")
    elements = elements[(elements.span >= 110) & (elements.span <= 150)].copy()
    elements["tss_dist"] = [
        nearest_tss(tss, str(row.chrom), int(row.start0) + int(row.span) // 2)
        for row in elements.itertuples()
    ]
    elements = elements[elements.tss_dist.notna()]

    fasta = args.elements / "element_cne_genome.fas"
    selected: list[dict] = []

    def collect(candidates: pd.DataFrame, group: str, limit: int, shuffle: bool = False):
        count = 0
        for row in candidates.itertuples():
            window = load_windows(fasta, int(row.offset), int(row.nbytes), species, tokenizer, args.window, query)
            if window is None:
                continue
            hits = []
            if not shuffle:
                seq = window[:, query]
                for mid, prob in probs.items():
                    hit = scan_pwm(seq, prob, background=0.25)
                    if hit and hit[2] >= 2.0:
                        hits.append((matrices[mid]["name"], hit[0], hit[0] + prob.shape[1], hit[2]))
                if len(hits) < 2:
                    continue
            else:
                shuffled = dinuc_shuffle(
                    "".join(tokenizer.vocab[int(x)] for x in window[:, query]), __import__("random").Random(int(row.start0))
                )
                ids = tokenize(shuffled, tokenizer)
                window = window.copy()
                window[:, query] = ids[: args.window]
            selected.append({"group": group, "id": row.element_id, "chrom": row.chrom,
                             "start": int(row.start0), "span": int(row.span),
                             "tss_dist": int(row.tss_dist), "window": window, "hits": hits})
            count += 1
            if count >= limit:
                return

    proximal = pd.read_csv(args.candidates, sep="\t").rename(columns={"id": "element_id", "start": "start0"})
    proximal = proximal[proximal.tss_dist <= 100]
    collect(proximal, "proximal", args.n_per_group)
    isolated = elements[elements.tss_dist >= 50000].sort_values("tss_dist")
    collect(isolated, "isolated", args.n_per_group)
    collect(proximal, "shuffled", args.n_per_group, shuffle=True)

    print(f"selected {len(selected)} windows", flush=True)
    records = []
    for entry in selected:
        window = entry["window"]
        ref_probs = forward_all(model, [window], query, pairwise, torch.device(args.device), args.batch_size)[0]
        dependency = np.full((args.window, args.window), np.nan, dtype=np.float32)
        for position in range(args.window):
            reference_base = int(window[position, query])
            probes = []
            for base_id in range(1, 5):
                if base_id == reference_base:
                    continue
                probe = window.copy()
                probe[position, query] = base_id
                probes.append(probe)
            logps = forward_all(model, probes, query, pairwise, torch.device(args.device), args.batch_size)
            for row in logps:
                dependency[position] = np.max(np.abs(row - ref_probs), axis=-1)
        scores = block_scores(dependency)
        motif_mask = np.zeros(len(scores), dtype=bool)
        for _, start, stop, _ in entry["hits"]:
            motif_mask[max(0, start - 5) : min(len(scores), stop)] = True
        motif_values = scores[motif_mask]
        background_values = scores[~motif_mask]
        records.append({
            "group": entry["group"], "id": entry["id"], "chrom": entry["chrom"],
            "start": entry["start"], "span": entry["span"], "tss_dist": entry["tss_dist"],
            "n_motifs": len(entry["hits"]),
            "motif_block": float(np.nanmean(motif_values)) if len(motif_values) else np.nan,
            "background_block": float(np.nanmean(background_values)) if len(background_values) else np.nan,
            "delta_block": float(np.nanmean(motif_values) - np.nanmean(background_values))
            if len(motif_values) and len(background_values) else np.nan,
        })
        print(f"  {entry['group']} {entry['id']} motifs={len(entry['hits'])} delta={records[-1]['delta_block']:.3f}", flush=True)

    frame = pd.DataFrame(records)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out_dir / "dependency_block_scan.parquet", index=False)
    summary = frame.groupby("group", as_index=False).agg(
        n=("delta_block", "size"), mean_delta=("delta_block", "mean"),
        median_delta=("delta_block", "median"), sd_delta=("delta_block", "std"),
        mean_motif=("motif_block", "mean"), mean_background=("background_block", "mean"),
    )
    summary.to_csv(args.out_dir / "dependency_block_scan_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    groups = ["proximal", "isolated", "shuffled"]
    data = [frame[frame.group == g]["delta_block"].dropna().values for g in groups]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False)
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels(groups, rotation=15)
    for patch in bp["boxes"]:
        patch.set_facecolor("#4C72B0")
        patch.set_alpha(0.7)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylabel("motif block - background block")
    fig.tight_layout()
    fig.savefig(args.out_dir / "dependency_block_delta.png", dpi=200)
    plt.close(fig)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()

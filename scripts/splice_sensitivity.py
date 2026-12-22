"""Splice-motif sensitivity test on the genomic exon corpus (no training).

Each exon element is ``[64 bp upstream intron][CDS core][64 bp downstream intron]``.
The core bounds are recovered from the query row by counting 64 non-gap bases
from each side, which gives the canonical donor (first two intronic columns) and
acceptor (last two intronic columns).

For every tested column the *whole column* is masked (all species) so the model
cannot copy the answer from an ortholog, and the margin

    margin = mean_alt [ log P(true base) - log P(alt base) ]

is computed at the query species.  If the model learned splice grammar, the
canonical GT/AG columns should show a much larger margin than random intronic
columns.

Example
-------
    PYTHONPATH=src python scripts/splice_sensitivity.py \
      --elements data-root/raw/Amniota_exon64/elements.fas \
      --model outputs/axial-exon64/model.pt \
      --phylo data-root/prepared-phylo-dist/Amniota_exon64 \
      --species-order data-root/prepared-phylo-dist/Amniota_exon64/species.txt \
      --query-species Homo_sapiens --limit 2000 --stride 60 \
      --out /tmp/splice_exon64.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from metazoangpn.models.axial import GAP, MASK_ID, AxialMSA, resolve_dist_scale
from metazoangpn.data.common import chrom_from_accession

FLANK = 64
BASE_ID = {"A": 1, "C": 2, "G": 3, "T": 4}


def auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def core_bounds(row: str) -> tuple[int, int] | None:
    count, start = 0, None
    for i, ch in enumerate(row):
        if ch == "-":
            continue
        count += 1
        if count == FLANK:
            start = i + 1
            break
    count, end = 0, None
    for i in range(len(row) - 1, -1, -1):
        if row[i] == "-":
            continue
        count += 1
        if count == FLANK:
            end = i - 1
            break
    if start is None or end is None or start > end:
        return None
    return start, end


def read_blocks(path: Path, limit: int, stride: int):
    block: dict[str, str] = {}
    headers: dict[str, str] = {}
    name = None
    chunks: list[str] = []
    kept = 0
    seen = 0

    def finish() -> dict[str, str]:
        return {k: "".join(v) if isinstance(v, list) else v for k, v in block.items()}

    for line in path.open():
        if line.startswith("###"):
            if name is not None:
                block[name] = "".join(chunks)
            if block:
                seen += 1
                if seen % stride == 0:
                    yield block, headers
                    kept += 1
                    if kept >= limit:
                        return
            block, headers, name, chunks = {}, {}, None, []
            continue
        if line.startswith(">"):
            if name is not None:
                block[name] = "".join(chunks)
            header = line[1:].strip()
            name = header.split(".")[0]
            headers[name] = header
            chunks = []
        else:
            chunks.append(line.strip())
    if name is not None:
        block[name] = "".join(chunks)
    if block:
        yield block, headers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--species-order", type=Path, required=True)
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--stride", type=int, default=60)
    parser.add_argument("--n-random", type=int, default=10)
    parser.add_argument("--require-canonical", action="store_true",
                        help="keep only internal exons with canonical GT...AG (drops UTR flanks)")
    parser.add_argument("--holdout-chroms", default=None,
                        help="restrict to these query-species chromosomes (comma separated)")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--dist-scale", type=float, default=None,
                        help="fixed distance scale; default: read from checkpoint config.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    species = [l.strip() for l in args.species_order.read_text().splitlines() if l.strip()]
    query = species.index(args.query_species)
    n_species = len(species)

    pairwise = torch.tensor(np.load(args.phylo / "pairwise.npy"), dtype=torch.float32,
                            device=args.device)
    dist_scale = resolve_dist_scale(args.model, args.dist_scale)
    model = AxialMSA(n_species, 0, dim=512, heads=8, layers=8, ffn=2048)
    state = torch.load(args.model, map_location="cpu")
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval().to(args.device)

    rng = np.random.default_rng(0)
    tasks = []  # (tokens, position, kind)
    n_blocks = 0
    holdout = ({c.strip() for c in args.holdout_chroms.split(",") if c.strip()}
               if args.holdout_chroms else None)
    for block, headers in read_blocks(args.elements, args.limit, args.stride):
        if holdout is not None:
            header = headers.get(args.query_species, "")
            accession = header.split(".", 1)[1].rsplit(":", 1)[0][:-1] if "." in header else ""
            chrom = chrom_from_accession(accession)
            if chrom not in holdout:
                continue
        row = block.get(args.query_species)
        if not row:
            continue
        bounds = core_bounds(row)
        if bounds is None:
            continue
        core_start, core_end = bounds
        length = len(row)
        if args.require_canonical:
            donor = row[core_end + 1:core_end + 3].upper()
            acceptor = row[core_start - 2:core_start].upper()
            if donor != "GT" or acceptor != "AG" or core_start < 2 or core_end + 3 > length:
                continue
        motif = {
            "donor": [core_end + 1, core_end + 2],
            "acceptor": [core_start - 2, core_start - 1],
        }
        used = {p for positions in motif.values() for p in positions}
        intronic = [i for i in range(length) if (i < core_start or i > core_end) and i not in used]
        if len(intronic) < args.n_random:
            continue
        controls = rng.choice(intronic, size=args.n_random, replace=False).tolist()

        matrix = np.full((length, n_species), GAP, dtype=np.int64)
        for sp_name, seq in block.items():
            if sp_name not in species:
                continue
            ids = [BASE_ID.get(ch, GAP) for ch in seq]
            matrix[:, species.index(sp_name)] = ids[:length]

        for kind, positions in motif.items():
            for p in positions:
                if 0 <= p < length:
                    tasks.append((matrix.copy(), p, kind))
        for p in controls:
            tasks.append((matrix.copy(), p, "random"))
        n_blocks += 1

    print(f"blocks: {n_blocks}  tasks: {len(tasks)}", flush=True)

    results = {"donor": [], "acceptor": [], "random": []}
    from collections import defaultdict

    by_shape: dict[tuple, list] = defaultdict(list)
    for task in tasks:
        by_shape[task[0].shape].append(task)
    processed = 0
    for shape, group in by_shape.items():
      for start in range(0, len(group), args.batch):
        chunk = group[start : start + args.batch]
        tokens = torch.from_numpy(np.stack([c[0] for c in chunk])).to(args.device)
        positions = torch.tensor([c[1] for c in chunk], device=args.device)
        batch_idx = torch.arange(len(chunk), device=args.device)
        present = (tokens != GAP).any(dim=1)
        masked = tokens.clone()
        masked[batch_idx, positions, :] = MASK_ID
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(masked, pairwise, present, dist_scale=dist_scale)
        logp = logits[batch_idx, positions, query, :].float().log_softmax(-1)
        true_ids = tokens[batch_idx, positions, query]
        for k, (_, _, kind) in enumerate(chunk):
            tid = int(true_ids[k])
            if tid not in (1, 2, 3, 4):
                continue
            alts = [b for b in (1, 2, 3, 4) if b != tid]
            margin = float(np.mean([logp[k, tid].item() - logp[k, b].item() for b in alts]))
            results[kind].append(margin)
        processed += len(chunk)
        if processed % 3200 < args.batch:
            print(f"  {processed}/{len(tasks)}", flush=True)

    summary = {kind: {"n": len(v), "mean_margin": float(np.mean(v)), "sd": float(np.std(v))}
               for kind, v in results.items()}
    canonical = np.array(results["donor"] + results["acceptor"])
    random_ = np.array(results["random"])
    scores = np.concatenate([canonical, random_])
    labels = np.concatenate([np.ones(len(canonical)), np.zeros(len(random_))])
    summary["auc_canonical_vs_random"] = auc(labels, scores)
    summary["model"] = str(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Score variants with a single-species (N=1) input on a multi-species model.

Used for the cross-taxon zero-shot probe: a model trained on an amniote MSA is
fed one species row (the query) with every other species masked out.  This is
out of distribution for the model, so the experiment always needs an in-domain
N=1 control (human) to separate "wrong taxon" from "wrong input shape".

Score = mean over strands of logP(alt) - logP(ref) at the variant position
(positive = the alternate allele is less likely, i.e. predicted deleterious).

Example
-------
    python benchmark/scripts/score_variants_single.py \
      --model outputs/axial-amniota/model.pt \
      --phylo data-root/prepared-phylo-dist/Amniota_ext64_new \
      --species-order data-root/prepared-phylo-dist/Amniota_ext64_new/species.txt \
      --genome /data01/.../Drosophila_melanogaster.fa.gz \
      --chrom-map benchmark/data/scaffolds/dm6/chrom_map.tsv \
      --variants benchmark/data/raw/songlab/flybase_lethal/test.parquet \
      --out benchmark/results/axial/flybase_lethal__amniota_n1.parquet
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from metazoangpn.models.axial import GAP, AxialMSA

COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
BASE_ID = {"A": 1, "C": 2, "G": 3, "T": 4}


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


def load_windows(genome: Path, wanted: dict[str, tuple[int, int]]) -> dict[str, str]:
    """Stream the genome once and return the requested 1-based intervals."""
    by_chrom: dict[str, list[tuple[int, int, str]]] = {}
    for key, (chrom, lo, hi) in wanted.items():
        by_chrom.setdefault(chrom, []).append((lo - 1, hi, key))
    for chrom in by_chrom:
        by_chrom[chrom].sort()

    out: dict[str, str] = {}
    opener = gzip.open if genome.suffix == ".gz" else open
    current = None
    buf: list[str] = []
    intervals: list[tuple[int, int, str]] = []

    def flush() -> None:
        if current is None or current not in by_chrom:
            return
        seq = "".join(buf).upper()
        for start, end, key in intervals:
            out[key] = seq[start:end]

    with opener(genome, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                flush()
                buf = []
                current = line[1:].split()[0]
                intervals = by_chrom.get(current, [])
            else:
                buf.append(line.strip())
    flush()
    return out


def to_tokens(seqs: list[str], n_species: int) -> np.ndarray:
    tokens = np.zeros((len(seqs), len(seqs[0]), n_species), dtype=np.int64)
    for i, seq in enumerate(seqs):
        tokens[i, :, 0] = [BASE_ID.get(ch, GAP) for ch in seq]
    return tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--species-order", type=Path, required=True)
    parser.add_argument("--genome", type=Path, required=True)
    parser.add_argument("--chrom-map", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    species = [l.strip() for l in args.species_order.read_text().splitlines() if l.strip()]
    n_species = len(species)
    chrom_map = dict(
        line.split("\t") for line in args.chrom_map.read_text().splitlines()[1:] if "\t" in line
    )

    variants = pd.read_parquet(args.variants)
    if not variants.index.is_unique:
        print("WARNING: duplicate index in benchmark file; resetting", flush=True)
    variants = variants.reset_index(drop=True)
    if args.limit:
        variants = variants.head(args.limit)
    half = args.window // 2

    # window extraction plan
    wanted: dict[int, tuple[str, int, int]] = {}
    for idx, row in variants.iterrows():
        acc = chrom_map.get(str(row["chrom"]))
        if acc is None:
            continue
        pos = int(row["pos"])
        wanted[idx] = (acc, max(1, pos - half), pos + half - 1)

    print(f"variants: {len(variants)}  windows requested: {len(wanted)}", flush=True)
    seqs = load_windows(args.genome, wanted)

    model = AxialMSA(n_species, args.window, dim=512, heads=8, layers=8, ffn=2048)
    state = torch.load(args.model, map_location="cpu")
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval().to(args.device)

    present = torch.zeros(1, n_species, dtype=torch.bool, device=args.device)
    present[0, 0] = True
    dist = torch.zeros(1, n_species, n_species, dtype=torch.float32, device=args.device)

    def logp(batch_seqs: list[str]) -> np.ndarray:
        tokens = torch.from_numpy(to_tokens(batch_seqs, n_species)).to(args.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tokens, dist.expand(len(batch_seqs), -1, -1), present.expand(len(batch_seqs), -1))
        return logits[:, half, 0, :].float().log_softmax(-1).cpu().numpy()

    records = []
    items = [(i, s) for i, s in seqs.items()]
    for start in range(0, len(items), args.batch):
        chunk = items[start : start + args.batch]
        fwd, rev, metas = [], [], []
        for idx, seq in chunk:
            if len(seq) != args.window:
                continue
            ref = str(variants.at[idx, "ref"]).upper()
            alt = str(variants.at[idx, "alt"]).upper()
            center = half
            if seq[center] != ref:
                continue  # ref mismatch against this assembly
            fwd.append(seq)
            rev.append(revcomp(seq))
            metas.append((idx, ref, alt))
        if not fwd:
            continue
        lr_f = logp(fwd)
        lr_r = logp(rev)
        for k, (idx, ref, alt) in enumerate(metas):
            rf, af = BASE_ID[ref], BASE_ID[alt]
            rr, ar = BASE_ID[ref.translate(COMPLEMENT)], BASE_ID[alt.translate(COMPLEMENT)]
            llr = 0.5 * ((lr_f[k, af] - lr_f[k, rf]) + (lr_r[k, ar] - lr_r[k, rr]))
            records.append({"row": int(idx), "llr": float(llr)})
        print(f"  {min(start + args.batch, len(items))}/{len(items)}", flush=True)

    frame = pd.DataFrame(records).set_index("row")
    merged = variants.join(frame, how="left")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(args.out, index=False)
    print(json.dumps({"variants": len(variants), "scored": int(merged["llr"].notna().sum())}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

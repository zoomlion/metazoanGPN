"""Human VEP scoring for the symmetric Axial MSA Transformer.

Species-agnostic: no target species, no anchor.  For each variant the window's
species are placed into the model order, the query species' token at the centre
column is replaced by [MASK], and the forward/reverse-complement ref/alt logit
differences are averaged.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from gpn.data import ReverseComplementer, Tokenizer  # noqa: E402
from metazoangpn.models.axial import AxialMSA, GAP, MASK_ID, VOCAB, resolve_dist_scale  # noqa: E402

# token id complement: gap->gap, A<->T, C<->G, mask->mask
COMPLEMENT = {0: 0, 1: 4, 2: 3, 3: 2, 4: 1, 5: 5}
COMP_LUT = np.array([0, 4, 3, 2, 1, 5], dtype=np.int64)
BASE_LUT = np.zeros(256, dtype=np.int64)
for _ch, _tok in ((b"A", 1), (b"a", 1), (b"C", 2), (b"c", 2), (b"G", 3), (b"g", 3), (b"T", 4), (b"t", 4)):
    BASE_LUT[_ch[0]] = _tok
_STARTS: dict[str, list[int]] = {}


def load_index(path: Path):
    by_chrom = {}
    with path.open() as handle:
        handle.readline()
        for line in handle:
            element_id, offset, nbytes, chrom, start0, span, _ = line.rstrip("\n").split("\t")
            by_chrom.setdefault(chrom, []).append(
                (int(start0), int(start0) + int(span), int(offset), int(nbytes))
            )
    for intervals in by_chrom.values():
        intervals.sort()
    return by_chrom


def find_element(by_chrom, chrom, pos0):
    intervals = by_chrom.get(chrom)
    if not intervals:
        return None
    starts = _STARTS.get(chrom)
    if starts is None:
        starts = [interval[0] for interval in intervals]
        _STARTS[chrom] = starts
    index = int(np.searchsorted(starts, pos0, side="right")) - 1
    if index < 0:
        return None
    start0, end0, offset, nbytes = intervals[index]
    if start0 <= pos0 < end0:
        return start0, offset, nbytes
    return None


def parse_block(path: Path, offset: int, nbytes: int) -> dict[str, str]:
    with path.open("rb") as handle:
        handle.seek(offset)
        text = handle.read(nbytes).decode("ascii", errors="replace")
    rows = {}
    header = None
    for line in text.splitlines():
        if line.startswith(">"):
            header = line[1:].split(".")[0]
            rows[header] = []
        elif header is not None:
            rows[header].append(line.strip())
    return {name: "".join(parts) for name, parts in rows.items()}


def revcomp_tokens(tokens: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(
        [COMPLEMENT[i] for i in range(VOCAB)], dtype=tokens.dtype, device=tokens.device
    )
    return table[tokens.flip(1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--species-order", type=Path, required=True)
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--dist-scale", type=float, default=None,
        help="fixed phylogenetic distance scale; default: per-batch max")
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--ffn", type=int, default=2048)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    species = [line.strip() for line in args.species_order.read_text().splitlines() if line.strip()]
    query = species.index(args.query_species)
    index = load_index(args.elements / "elements.tsv")
    fas_path = args.elements / "element_cne_genome.fas"
    variants = pd.read_parquet(args.variants)
    pairwise = torch.tensor(
        np.load(args.phylo / "pairwise.npy"), dtype=torch.float32, device=args.device
    )

    dist_scale = resolve_dist_scale(args.model, args.dist_scale)
    model = AxialMSA(
        len(species), args.window, dim=args.dim, heads=args.heads,
        layers=args.layers, ffn=args.ffn,
    )
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval().to(args.device)

    tokenizer = Tokenizer()
    vocab_index = {base: i for i, base in enumerate(tokenizer.vocab)}
    species_index = {name: i for i, name in enumerate(species)}
    half = args.window // 2
    records: list[dict] = []

    from functools import lru_cache

    @lru_cache(maxsize=2048)
    def block_tokens(offset: int, nbytes: int) -> np.ndarray:
        block = parse_block(fas_path, offset, nbytes)
        length = max((len(seq) for seq in block.values()), default=0)
        matrix = np.full((length, len(species)), GAP, dtype=np.int64)
        for name, sequence in block.items():
            position = species_index.get(name)
            if position is None:
                continue
            raw = np.frombuffer(sequence.encode("ascii", "replace"), dtype=np.uint8)
            matrix[: raw.size, position] = BASE_LUT[raw]
        return matrix

    t0 = time.time()
    n_var = len(variants)
    chrom_col = variants["chrom"].astype(str).tolist()
    pos_col = variants["pos"].to_numpy(dtype=np.int64).tolist()
    ref_col = variants["ref"].astype(str).str.upper().tolist()
    alt_col = variants["alt"].astype(str).str.upper().tolist()
    comp_table = torch.tensor(COMP_LUT, dtype=torch.long, device=args.device)
    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else nullcontext()

    for start in range(0, n_var, args.batch):
        end = min(start + args.batch, n_var)
        matrices = np.full(
            (end - start, args.window, len(species)), GAP, dtype=np.int64
        )
        refs, alts, matches, elements = [], [], [], []
        for row_index in range(end - start):
            vi = start + row_index
            chrom = chrom_col[vi]
            pos0 = pos_col[vi] - 1
            ref = ref_col[vi]
            alt = alt_col[vi]
            hit = find_element(index, chrom, pos0)
            refs.append(ref); alts.append(alt)
            if hit is None:
                matches.append(False); elements.append(None)
                continue
            start0, offset, nbytes = hit
            matrix = block_tokens(offset, nbytes)
            column = pos0 - start0
            left = column - half
            start_col = max(0, left)
            end_col = min(matrix.shape[0], left + args.window)
            matrices[row_index, start_col - left : end_col - left] = matrix[start_col:end_col]
            base_id = int(matrix[column, query]) if 0 <= column < matrix.shape[0] else GAP
            matches.append(tokenizer.vocab[base_id] == ref)
            elements.append(offset)

        tokens = torch.from_numpy(matrices).to(args.device, non_blocking=True)
        present = (tokens != GAP).any(dim=1)
        inp = tokens.clone()
        inp[:, half, query] = MASK_ID
        inp_r = comp_table[inp.flip(1)]
        with torch.inference_mode(), amp_ctx:
            logits_f = model(inp, pairwise, present, dist_scale=dist_scale)
            logits_r = model(inp_r, pairwise, present, dist_scale=dist_scale)
        ref_ids = torch.tensor([vocab_index.get(r, GAP) for r in refs], device=args.device)
        alt_ids = torch.tensor([vocab_index.get(a, GAP) for a in alts], device=args.device)
        rev_ref = comp_table[ref_ids]
        rev_alt = comp_table[alt_ids]
        rows = torch.arange(end - start, device=args.device)
        f = logits_f[rows, half, query].float()
        r = logits_r[rows, args.window - 1 - half, query].float()
        scores = (
            (f.gather(1, alt_ids[:, None]).squeeze(1) - f.gather(1, ref_ids[:, None]).squeeze(1))
            + (r.gather(1, rev_alt[:, None]).squeeze(1) - r.gather(1, rev_ref[:, None]).squeeze(1))
        ) * 0.5
        scores = scores.cpu().numpy()
        for position in range(end - start):
            vi = start + position
            records.append(
                {
                    "chrom": chrom_col[vi],
                    "pos": int(pos_col[vi]),
                    "ref": refs[position],
                    "alt": alts[position],
                    "score": float(scores[position]),
                    "ref_match": bool(matches[position]),
                    "element_id": elements[position],
                }
            )
        print(f"  {end}/{n_var}", flush=True)

    pd.DataFrame(records).to_parquet(args.out)
    print(f"wrote {args.out}  total_sec={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()

"""VEP scoring on the genomic exon corpus (coding variants).

Same model protocol as ``metazoangpn.evaluation.vep`` (mask the query base,
average forward and reverse-complement ref/alt log-odds), but the 128 bp window
is cut from an exon element (``[64 bp upstream][CDS core][64 bp downstream]``)
instead of a CNE block.

A variant is located by binary-searching the human genomic span of each element,
then walking the human row to the matching alignment column.  Element blocks are
delimited by ``###``; the byte range is taken from the index offset up to the
next block offset (the stored ``nbytes`` is not trusted).

Example
-------
    PYTHONPATH=src python benchmark/scripts/vep_exon.py \
      --model outputs/axial-mix64-ho-all/model.pt \
      --elements data-root/raw/Amniota_exon64/elements.fas \
      --index benchmark/data/scaffolds/exon64_index.parquet \
      --species-order data-root/prepared-phylo-dist/Amniota_exon64/species.txt \
      --phylo data-root/prepared-phylo-dist/Amniota_exon64 \
      --variants benchmark/data/curated/clinvar_vs_benign/variants.parquet \
      --out benchmark/results/axial/clinvar__mix64_ho_all.parquet
"""

from __future__ import annotations

import argparse
import mmap
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gpn.data import Tokenizer
from metazoangpn.models.axial import GAP, MASK_ID, VOCAB, AxialMSA, resolve_dist_scale

COMPLEMENT = {0: 0, 1: 4, 2: 3, 3: 2, 4: 1, 5: 5}
COMP_CHAR = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}


class BlockReader:
    """Random access to ``###``-delimited FASTA blocks via mmap."""

    def __init__(self, path: Path) -> None:
        self.handle = path.open("rb")
        self.data = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ)
        self.size = len(self.data)

    def close(self) -> None:
        self.data.close()
        self.handle.close()

    def read(self, start: int, stop: int) -> dict[str, str]:
        chunk = self.data[start:stop].decode("ascii", "replace")
        rows: dict[str, list[str]] = {}
        header = None
        for line in chunk.splitlines():
            if line.startswith(">"):
                header = line[1:].split(".")[0]
                rows[header] = []
            elif header is not None:
                rows[header].append(line.strip())
        return {k: "".join(v) for k, v in rows.items()}


def block_stops(frame: pd.DataFrame) -> dict[int, int]:
    """Map each block offset to the offset of the next block."""
    offsets = np.sort(frame["offset"].to_numpy())
    stops = dict(zip(offsets[:-1].tolist(), offsets[1:].tolist()))
    return stops


def column_for(seq: str, base_index: int) -> int | None:
    """Alignment column of the base_index-th (0-based) non-gap base."""
    nongap = np.flatnonzero(np.frombuffer(seq.encode("ascii"), dtype=np.uint8) != 45)
    if base_index < 0 or base_index >= len(nongap):
        return None
    return int(nongap[base_index])


def load_state(path: Path, model: torch.nn.Module) -> None:
    state = torch.load(path, map_location="cpu")
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)


def locate(row, by_chrom, starts, stops, reader, args, vocab_index):
    chrom = str(row["chrom"])
    if not chrom.startswith("chr"):
        chrom = "chr" + chrom
    table = by_chrom.get(chrom)
    if table is None:
        return None
    pos = int(row["pos"])
    j = int(np.searchsorted(starts[chrom], pos, side="right")) - 1
    for k in range(max(j - 1, 0), min(j + 3, len(table))):
        block = table.iloc[k]
        if not (block["start"] <= pos <= block["end"]):
            continue
        offset = int(block["offset"])
        stop = stops.get(offset, reader.size)
        rows = reader.read(offset, stop)
        human = rows.get(args.query_species)
        if not human:
            return None
        base_index = (pos - int(block["start"])) if block["strand"] == "+" \
            else (int(block["end"]) - pos)
        if base_index < 0 or len(human) < base_index + 1:
            return None
        col = column_for(human, base_index)
        if col is None:
            return None
        return {"rows": rows, "col": col, "human": human,
                "strand": str(block["strand"])}
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--species-order", type=Path, required=True)
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dist-scale", type=float, default=None,
                        help="fixed distance scale; default: read from checkpoint config.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    species = [l.strip() for l in args.species_order.read_text().splitlines() if l.strip()]
    query = species.index(args.query_species)
    position_of = {name: i for i, name in enumerate(species)}

    index = pd.read_parquet(args.index)
    by_chrom = {c: g.sort_values("start").reset_index(drop=True) for c, g in index.groupby("chrom")}
    starts = {c: g["start"].to_numpy() for c, g in by_chrom.items()}
    stops = block_stops(index)

    variants = pd.read_parquet(args.variants).reset_index(drop=True)
    if args.limit:
        variants = variants.head(args.limit)
    label_col = "y" if "y" in variants.columns else "label"

    pairwise = torch.tensor(np.load(args.phylo / "pairwise.npy"), dtype=torch.float32,
                            device=args.device)
    dist_scale = resolve_dist_scale(args.model, args.dist_scale)
    model = AxialMSA(len(species), args.window, dim=512, heads=8, layers=8, ffn=2048)
    load_state(args.model, model)
    model.eval().to(args.device)

    tokenizer = Tokenizer()
    vocab_index = {b: i for i, b in enumerate(tokenizer.vocab)}
    half = args.window // 2

    reader = BlockReader(args.elements)
    matrices: list[np.ndarray | None] = []
    refs: list[str] = []
    alts: list[str] = []
    locatable = 0
    for n_seen, (_, row) in enumerate(variants.iterrows(), start=1):
        if n_seen % 10000 == 0:
            print(f"  locate {n_seen}/{len(variants)}  hits={locatable}", flush=True)
        hit = locate(row, by_chrom, starts, stops, reader, args, vocab_index)
        if hit is None:
            matrices.append(None)
            refs.append("")
            alts.append("")
            continue
        human, col = hit["human"], hit["col"]
        ref = str(row["ref"]).upper()
        alt = str(row["alt"]).upper()
        if hit["strand"] == "-":  # element is in transcript orientation
            ref = COMP_CHAR.get(ref, ref)
            alt = COMP_CHAR.get(alt, alt)
        if human[col].upper() != ref:
            matrices.append(None)
            refs.append("")
            alts.append("")
            continue
        length = len(human)
        lo = col - half
        start_col = max(0, lo)
        end_col = min(length, lo + args.window)
        matrix = np.full((args.window, len(species)), GAP, dtype=np.int8)
        for name, seq in hit["rows"].items():
            position = position_of.get(name)
            if position is None or len(seq) < end_col:
                continue
            ids = np.array([vocab_index.get(ch.upper(), 0) for ch in seq[start_col:end_col]], dtype=np.int8)
            matrix[start_col - lo: end_col - lo, position] = ids
        matrices.append(matrix)
        refs.append(ref)
        alts.append(alt)
        locatable += 1
    reader.close()

    print(f"variants: {len(variants)}  locatable: {locatable}", flush=True)

    def revcomp(tokens: torch.Tensor) -> torch.Tensor:
        table = torch.tensor([COMPLEMENT[i] for i in range(VOCAB)], dtype=tokens.dtype,
                             device=tokens.device)
        return table[tokens.flip(1)]

    out_scores = np.full(len(variants), np.nan)
    hits = [i for i, m in enumerate(matrices) if m is not None]
    for start in range(0, len(hits), args.batch):
        ids = hits[start: start + args.batch]
        tokens = torch.from_numpy(np.stack([matrices[i] for i in ids])).long().to(args.device)
        present = (tokens != GAP).any(dim=1)
        inp = tokens.clone()
        inp[:, half, query] = MASK_ID
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits_f = model(inp, pairwise, present, dist_scale=dist_scale)
            logits_r = model(revcomp(inp), pairwise, present, dist_scale=dist_scale)
        ref_ids = torch.tensor([vocab_index.get(refs[i], 0) for i in ids], device=args.device)
        alt_ids = torch.tensor([vocab_index.get(alts[i], 0) for i in ids], device=args.device)
        rows = torch.arange(len(ids), device=args.device)
        f = logits_f[rows, half, query]
        r = logits_r[rows, args.window - 1 - half, query]
        rev_ref = torch.tensor([COMPLEMENT[int(x)] for x in ref_ids.tolist()], device=args.device)
        rev_alt = torch.tensor([COMPLEMENT[int(x)] for x in alt_ids.tolist()], device=args.device)
        scores = (
            (f.gather(1, alt_ids[:, None]).squeeze(1) - f.gather(1, ref_ids[:, None]).squeeze(1))
            + (r.gather(1, rev_alt[:, None]).squeeze(1) - r.gather(1, rev_ref[:, None]).squeeze(1))
        ) / 2
        for k, i in enumerate(ids):
            out_scores[i] = float(scores[k])
        if start % (args.batch * 20) == 0:
            print(f"  {start + len(ids)}/{len(hits)}", flush=True)

    out = variants[[c for c in ("dataset", "chrom", "pos", "ref", "alt", label_col, "consequence")
                    if c in variants.columns]].copy()
    out = out.rename(columns={label_col: "label"})
    out["score"] = out_scores
    out["ref_match"] = np.isfinite(out_scores)
    out["ref_used"] = refs
    out["alt_used"] = alts
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"wrote {args.out}  scored={int(np.isfinite(out_scores).sum())}")


if __name__ == "__main__":
    main()

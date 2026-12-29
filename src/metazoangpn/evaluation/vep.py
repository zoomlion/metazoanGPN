"""Human VEP scoring for the symmetric Axial MSA Transformer.

Species-agnostic: no target species, no anchor.  For each variant the window's
species are placed into the model order, the query species' token at the centre
column is replaced by [MASK], and the forward/reverse-complement ref/alt logit
differences are averaged.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from gpn.data import Tokenizer  # noqa: E402
from metazoangpn.models.axial import (  # noqa: E402
    AxialMSA,
    DEFAULT_DIST_SCALE,
    GAP,
    MASK_ID,
    VOCAB,
    resolve_arch_kwargs,
    resolve_col_attention_flags,
    resolve_dist_scale,
    resolve_stats_dim,
)
from metazoangpn.models.clade_axial import (  # noqa: E402
    build_clade_structure,
    is_clade_axial_checkpoint,
    load_clade_axial,
    pack_clade_tensors,
)
from metazoangpn.phylo.felsenstein import LEGACY_FELS_RATES  # noqa: E402

# token id complement: gap->gap, A<->T, C<->G, mask->mask
COMPLEMENT = {0: 0, 1: 4, 2: 3, 3: 2, 4: 1, 5: 5}
COMP_LUT = np.array([0, 4, 3, 2, 1, 5], dtype=np.int64)
BASE_LUT = np.zeros(256, dtype=np.int8)
for _ch, _tok in ((b"A", 1), (b"a", 1), (b"C", 2), (b"c", 2), (b"G", 3), (b"g", 3), (b"T", 4), (b"t", 4)):
    BASE_LUT[_ch[0]] = _tok
_STARTS: dict[str, list[int]] = {}


def parse_shard(spec: str) -> tuple[int, int]:
    parts = spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --shard {spec!r}; expected i/N (e.g. 0/4)")
    shard_id, n_shards = int(parts[0]), int(parts[1])
    if n_shards < 1 or not (0 <= shard_id < n_shards):
        raise ValueError(f"Invalid --shard {spec!r}; need 0 <= i < N and N >= 1")
    return shard_id, n_shards


def chunk_interleaved_order(
    chroms: list[str],
    positions: np.ndarray,
    shard_id: int = 0,
    n_shards: int = 1,
    chunk_size: int = 256,
) -> np.ndarray:
    n = len(chroms)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    sorted_idx = np.asarray(
        sorted(range(n), key=lambda i: (chroms[i], int(positions[i]))),
        dtype=np.int64,
    )
    if n_shards <= 1:
        return sorted_idx
    chunk_ids = np.arange(n, dtype=np.int64) // max(1, int(chunk_size))
    return sorted_idx[(chunk_ids % n_shards) == shard_id]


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
    parser.add_argument("--batch", type=int, default=128,
                        help="variants per forward+revcomp call (model sees 2*batch)")
    parser.add_argument("--shard", default="0/1",
                        help="chunk-interleaved shard i/N for multi-GPU runs (default: 0/1)")
    parser.add_argument("--shard-chunk", type=int, default=256)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--legacy-eye-mask", action="store_true")
    parser.add_argument("--dist-scale", type=float, default=None,
        help="fixed phylogenetic distance scale; default: per-batch max")
    parser.add_argument("--species-stats", type=Path, default=None,
        help="optional (N, D) float32 npy of genomic stats (auto-loaded from phylo/ when stats_dim>0)")
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--ffn", type=int, default=2048)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mask-key-shield", action="store_true", default=None,
                        help="shield non-self [MASK] keys; default: read from checkpoint config.json")
    parser.add_argument("--deadzone-tau", type=float, default=None,
                        help="adaptive close-relative deadzone tau; default: read from checkpoint config.json")
    parser.add_argument("--mask-clade-thres", type=float, default=0.0,
                        help="mask all close relatives with pairwise[query, s] <= this at center pos to prevent 2-hop leak")
    parser.add_argument("--neutral-alpha", type=float, default=0.0,
                        help="CladeAxial single-pass cLLR (v6/v7: main - alpha*neut; v8 neutral_prior_decouple: main + (1-alpha)*neut)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    shard_id, n_shards = parse_shard(args.shard)
    species = [line.strip() for line in args.species_order.read_text().splitlines() if line.strip()]
    query = species.index(args.query_species)
    index = load_index(args.elements / "elements.tsv")
    fas_path = args.elements / "element_cne_genome.fas"
    variants = pd.read_parquet(args.variants).reset_index(drop=True)
    orig_chroms = variants["chrom"].astype(str).tolist()
    orig_pos = variants["pos"].to_numpy(dtype=np.int64)
    sel_orig_idx = chunk_interleaved_order(
        orig_chroms, orig_pos, shard_id=shard_id, n_shards=n_shards, chunk_size=args.shard_chunk
    )
    variants = variants.iloc[sel_orig_idx].reset_index(drop=True)

    pairwise_np = np.load(args.phylo / "pairwise.npy")
    is_v6 = is_clade_axial_checkpoint(args.model)
    neutral_prior_decouple = False
    if is_v6:
        model, cfg = load_clade_axial(args.model, torch.device(args.device))
        neutral_prior_decouple = bool(cfg.get("neutral_prior_decouple", False))
        dist_scale = float(cfg.get("dist_scale", DEFAULT_DIST_SCALE)) if args.dist_scale is None else float(args.dist_scale)
        stats_dim = int(cfg.get("stats_dim", 0))
        cs = build_clade_structure(
            pairwise_np,
            clade_thres=float(cfg.get("clade_thres", 0.20)),
            auto_ratio=float(cfg.get("clade_auto_ratio", 0.20)),
        )
        sp_txt = args.phylo / "species.txt"
        nwk_p = args.phylo / "4d_tree.nwk"
        sp_names = [l.strip() for l in sp_txt.read_text().splitlines() if l.strip()] if sp_txt.is_file() else species
        fels_rates_cfg = cfg.get("fels_rates")
        fels_rates = tuple(float(r) for r in fels_rates_cfg) if fels_rates_cfg is not None else LEGACY_FELS_RATES
        ct = pack_clade_tensors(
            cs, torch.device(args.device),
            tree_nwk_path=nwk_p if nwk_p.is_file() else None,
            species_names=sp_names,
            pairwise=pairwise_np,
            dist_scale=dist_scale,
            fels_rates=fels_rates,
        )
        mask_cols_np = np.where(cs.clade_id == cs.clade_id[query])[0]
        mask_cols_t = torch.from_numpy(mask_cols_np).to(device=args.device, dtype=torch.long)
        species_stats_gpu = None
        if stats_dim > 0:
            st_path = args.species_stats or (args.phylo / "species_stats.npy")
            if st_path.is_file():
                species_stats_gpu = torch.from_numpy(np.load(st_path).astype(np.float32)[query : query + 1]).to(args.device)
        if args.compile and args.device.startswith("cuda"):
            torch.set_float32_matmul_precision("high")
            model.forward_hidden = torch.compile(model.forward_hidden, mode="default")  # type: ignore[method-assign]
    else:
        pairwise = torch.tensor(pairwise_np, dtype=torch.float32, device=args.device)
        if args.mask_clade_thres > 0.0:
            mask_cols_np = np.where(pairwise_np[query] <= float(args.mask_clade_thres))[0]
        else:
            mask_cols_np = np.array([query], dtype=np.int64)
        mask_cols_t = torch.from_numpy(mask_cols_np).to(device=args.device, dtype=torch.long)

        dist_scale = resolve_dist_scale(args.model, args.dist_scale)
        mask_key_shield, deadzone_tau = resolve_col_attention_flags(
            args.model, args.mask_key_shield, args.deadzone_tau
        )
        stats_dim = resolve_stats_dim(args.model)
        species_stats_gpu = None
        if stats_dim > 0:
            st_path = args.species_stats or (args.phylo / "species_stats.npy")
            if st_path.is_file():
                species_stats_gpu = torch.from_numpy(np.load(st_path).astype(np.float32)).to(args.device)
            else:
                print(f"WARNING: stats_dim={stats_dim} but {st_path} not found; passing zeros", flush=True)
                species_stats_gpu = torch.zeros((len(species), stats_dim), dtype=torch.float32, device=args.device)
        arch = resolve_arch_kwargs(args.model)
        model = AxialMSA(
            len(species), args.window,
            dim=int(arch["dim"]), heads=int(arch["heads"]),
            layers=int(arch["layers"]), ffn=int(arch["ffn"]),
            stats_dim=stats_dim,
            fix_gap_pos=bool(arch["fix_gap_pos"]),
            multiscale_rope=bool(arch["multiscale_rope"]),
            local_homolog_feats=bool(arch["local_homolog_feats"]),
            col_gate=bool(arch["col_gate"]),
            col_prior=float(arch["col_prior"]),
            ffn_type=str(arch["ffn_type"]),
        )
        model.load_state_dict(torch.load(args.model, map_location="cpu"))
        model.eval().to(args.device)
        if args.compile and args.device.startswith("cuda"):
            torch.set_float32_matmul_precision("high")
            model = torch.compile(model, mode="default")

    tokenizer = Tokenizer()
    vocab_index = {base: i for i, base in enumerate(tokenizer.vocab)}
    species_index = {name: i for i, name in enumerate(species)}
    half = args.window // 2
    rev_half = args.window - 1 - half
    records: list[dict] = []

    @lru_cache(maxsize=2048)
    def block_tokens(offset: int, nbytes: int) -> np.ndarray:
        block = parse_block(fas_path, offset, nbytes)
        length = max((len(seq) for seq in block.values()), default=0)
        matrix = np.full((length, len(species)), GAP, dtype=np.int8)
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
        b = end - start
        matrices = np.full(
            (b, args.window, len(species)), GAP, dtype=np.int8
        )
        refs, alts, matches, elements, ctx5s = [], [], [], [], []
        for row_index in range(b):
            vi = start + row_index
            chrom = chrom_col[vi]
            pos0 = pos_col[vi] - 1
            ref = ref_col[vi]
            alt = alt_col[vi]
            hit = find_element(index, chrom, pos0)
            refs.append(ref); alts.append(alt)
            if hit is None:
                matches.append(False); elements.append(None); ctx5s.append("")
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
            # Extract ungapped 5-mer context on query row around column
            q_col = matrix[:, query]
            if 0 <= column < q_col.size and q_col[column] in (1, 2, 3, 4):
                ng_idx = int((q_col[:column] != GAP).sum())
                ng = q_col[q_col != GAP]
                if 2 <= ng_idx < ng.size - 2:
                    five = ng[ng_idx - 2 : ng_idx + 3]
                    ctx5s.append("".join(tokenizer.vocab[int(t)] for t in five) if ((five >= 1) & (five <= 4)).all() else "")
                else:
                    ctx5s.append("")
            else:
                ctx5s.append("")

        tokens = torch.from_numpy(matrices).to(args.device, dtype=torch.long, non_blocking=True)
        present = (tokens != GAP).any(dim=1)
        inp = tokens.clone()
        inp[:, half, mask_cols_t] = MASK_ID
        # Pad the trailing partial batch under --compile so shape stays fixed at 2 * args.batch.
        b_eff = args.batch if (args.compile and b < args.batch) else b
        if b_eff != b:
            pad = b_eff - b
            inp = torch.nn.functional.pad(inp, (0, 0, 0, 0, 0, pad), value=GAP)
            present = torch.nn.functional.pad(present, (0, 0, 0, pad), value=False)
        inp_r = comp_table[inp.flip(1)]
        inp_both = torch.cat([inp, inp_r], dim=0)
        present_both = torch.cat([present, present], dim=0)
        pos_both = torch.empty(2 * b_eff, dtype=torch.long, device=args.device)
        pos_both[:b_eff] = half
        pos_both[b_eff:] = rev_half
        has_neutral = bool(is_v6 and getattr(model, "neutral_head", None) is not None)
        neut_both = None
        with torch.inference_mode(), amp_ctx:
            if is_v6:
                tgt_ids = inp_both[:, :, query : query + 1]
                tgt_sp = torch.full((2 * b_eff, 1), query, dtype=torch.long, device=args.device)
                tgt_st = species_stats_gpu.unsqueeze(0).expand(2 * b_eff, -1, -1) if species_stats_gpu is not None else None
                out_v6 = model(
                    tgt_ids,
                    inp_both,
                    tgt_sp,
                    ct["clade_id"],
                    ct["clade_onehot"],
                    ct["in_clade_dist"],
                    ct["clade_dist"],
                    in_clade_min_dist=ct["in_clade_min_dist"],
                    phylo_pack=ct.get("phylo_pack"),
                    target_mask_pos=(tgt_ids == MASK_ID),
                    target_stats=tgt_st,
                    dist_scale=dist_scale,
                    query_pos=pos_both,
                    query_target=0,
                    return_neutral=has_neutral,
                )
                if has_neutral:
                    logits_both, neut_both = out_v6
                else:
                    logits_both = out_v6
            else:
                logits_both = model(
                    inp_both,
                    pairwise,
                    present_both,
                    dist_scale=dist_scale,
                    legacy_eye_mask=args.legacy_eye_mask,
                    species_stats=species_stats_gpu,
                    mask_key_shield=mask_key_shield,
                    deadzone_tau=deadzone_tau,
                    query_pos=pos_both,
                    query_species=query,
                )
        logits_both = logits_both.float()
        f = logits_both[:b]
        r = logits_both[b_eff : b_eff + b]
        ref_ids = torch.tensor([vocab_index.get(r_, GAP) for r_ in refs], device=args.device)
        alt_ids = torch.tensor([vocab_index.get(a_, GAP) for a_ in alts], device=args.device)
        rev_ref = comp_table[ref_ids]
        rev_alt = comp_table[alt_ids]
        scores = (
            (f.gather(1, alt_ids[:, None]).squeeze(1) - f.gather(1, ref_ids[:, None]).squeeze(1))
            + (r.gather(1, rev_alt[:, None]).squeeze(1) - r.gather(1, rev_ref[:, None]).squeeze(1))
        ) * 0.5
        neut_np = None
        if neut_both is not None:
            neut_both = neut_both.float()
            nf = neut_both[:b]
            nr = neut_both[b_eff : b_eff + b]
            n_sc = (
                (nf.gather(1, alt_ids[:, None]).squeeze(1) - nf.gather(1, ref_ids[:, None]).squeeze(1))
                + (nr.gather(1, rev_alt[:, None]).squeeze(1) - nr.gather(1, rev_ref[:, None]).squeeze(1))
            ) * 0.5
            neut_np = n_sc.cpu().numpy()
            if neutral_prior_decouple:
                # v8: main_logits is already pure selection (alpha=1.0), so alpha=0..1 maps to +(1-alpha)*neut
                scores = scores + (1.0 - float(args.neutral_alpha)) * n_sc
            elif args.neutral_alpha != 0.0:
                scores = scores - float(args.neutral_alpha) * n_sc
        scores = scores.cpu().numpy()
        for position in range(b):
            vi = start + position
            rec = {
                "chrom": chrom_col[vi],
                "pos": int(pos_col[vi]),
                "ref": refs[position],
                "alt": alts[position],
                "score": float(scores[position]),
                "ref_match": bool(matches[position]),
                "element_id": elements[position],
                "context_5mer": ctx5s[position],
                "orig_idx": int(sel_orig_idx[vi]),
            }
            if neut_np is not None:
                rec["neutral_score"] = float(neut_np[position])
            records.append(rec)
        print(f"  {end}/{n_var}", flush=True)

    out_df = pd.DataFrame(records)
    if n_shards == 1 and len(out_df) > 0:
        out_df = out_df.sort_values("orig_idx", kind="mergesort").drop(columns=["orig_idx"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out)
    print(f"wrote {args.out}  shard={shard_id}/{n_shards}  total_sec={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()

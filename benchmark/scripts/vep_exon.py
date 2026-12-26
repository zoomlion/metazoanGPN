"""Fast VEP scoring on the genomic exon corpus (coding variants).

Same model protocol as ``metazoangpn.evaluation.vep`` (mask the query base,
average forward and reverse-complement ref/alt log-odds), but the 128 bp window
is cut from an exon element (``[64 bp upstream][CDS core][64 bp downstream]``).

Speed optimizations (identical scoring protocol; logits cast to fp32 before diff):
  - Global ``(chrom, pos)`` sort for LRU cache locality + chunk-interleaved
    multi-GPU sharding (``--shard i/N``) to prevent per-chromosome skew.
  - Precomputed NumPy arrays per chromosome (no ``DataFrame.iloc`` / ``iterrows``).
  - LRU-cached mmap FASTA block parsing + 256-byte NumPy LUT.
  - Single combined forward + reverse-complement batch call with target-position
    ``norm + head`` slicing (zero ``(2B, L, N, V)`` logits allocation).
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import lru_cache
import mmap
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from metazoangpn.models.axial import (
    DEFAULT_DIST_SCALE,
    GAP,
    MASK_ID,
    AxialMSA,
    resolve_arch_kwargs,
    resolve_col_attention_flags,
    resolve_dist_scale,
    resolve_stats_dim,
)
from metazoangpn.models.clade_axial import (
    build_clade_structure,
    is_clade_axial_checkpoint,
    load_clade_axial,
    pack_clade_tensors,
)
from metazoangpn.phylo.felsenstein import LEGACY_FELS_RATES

# Tokenizer vocab: '-'=0, 'A'=1, 'C'=2, 'G'=3, 'T'=4, '?'=5
LUT = np.zeros(256, dtype=np.int8)
for _ch, _tok in ((b"A", 1), (b"a", 1), (b"C", 2), (b"c", 2), (b"G", 3), (b"g", 3), (b"T", 4), (b"t", 4)):
    LUT[_ch[0]] = _tok

COMP_LUT = np.array([0, 4, 3, 2, 1, 5], dtype=np.int64)
BASE_TO_ID = {"A": 1, "C": 2, "G": 3, "T": 4}
COMP_CHAR = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}


def parse_shard(spec: str) -> tuple[int, int]:
    """Parse ``i/N`` shard specification (0-indexed ``i``, total ``N >= 1``)."""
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
    """Sort indices by ``(chrom, pos)`` then select chunk-interleaved shard.

    Contiguous ``chunk_size`` blocks keep ``BlockReader`` LRU hits high while
    round-robin assignment across shards prevents single-chromosome imbalance.
    """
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


class BlockReader:
    """Random access to ``###``-delimited FASTA blocks via mmap with LRU cache."""

    def __init__(self, path: Path, cache_size: int = 512) -> None:
        self.handle = path.open("rb")
        self.data = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ)
        self.size = len(self.data)
        self._read_cached = lru_cache(maxsize=cache_size)(self._read_uncached)

    def _read_uncached(self, start: int, stop: int) -> dict[str, bytes]:
        chunk = self.data[start:stop]
        rows: dict[str, list[bytes]] = {}
        header: str | None = None
        for line in chunk.splitlines():
            if line.startswith(b"###"):
                if rows:
                    break
                continue
            if line.startswith(b">"):
                header = line[1:].split(b".", 1)[0].decode("ascii", "replace")
                rows[header] = []
            elif header is not None:
                rows[header].append(line.strip())
        return {k: b"".join(v) for k, v in rows.items()}

    def read(self, start: int, stop: int) -> dict[str, bytes]:
        return self._read_cached(start, stop)

    def close(self) -> None:
        self._read_cached.cache_clear()
        self.data.close()
        self.handle.close()


def column_for(seq_bytes: bytes, base_index: int) -> int | None:
    """Alignment column of the base_index-th (0-based) non-gap base."""
    arr = np.frombuffer(seq_bytes, dtype=np.uint8)
    nongap = np.flatnonzero(arr != 45)  # b'-'
    if base_index < 0 or base_index >= nongap.size:
        return None
    return int(nongap[base_index])


def load_state(path: Path, model: torch.nn.Module) -> None:
    state = torch.load(path, map_location="cpu")
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)


def build_chrom_index(index: pd.DataFrame) -> tuple[dict[str, tuple], dict[int, int]]:
    offsets_sorted = np.sort(index["offset"].to_numpy(dtype=np.int64))
    stops = dict(zip(offsets_sorted[:-1].tolist(), offsets_sorted[1:].tolist()))
    by_chrom: dict[str, tuple] = {}
    for chrom, group in index.groupby("chrom", sort=False):
        g = group.sort_values("start")
        by_chrom[str(chrom)] = (
            g["start"].to_numpy(dtype=np.int64),
            g["end"].to_numpy(dtype=np.int64),
            g["offset"].to_numpy(dtype=np.int64),
            g["strand"].astype(str).tolist(),
        )
    return by_chrom, stops


def extract_5mer(seq_bytes: bytes, base_index: int) -> str:
    """Return 5 bp ungapped context centered on ``base_index`` (empty if edge/invalid)."""
    # Use cached/fast nongap slice from bytes directly
    arr = np.frombuffer(seq_bytes, dtype=np.uint8)
    nongap = arr[arr != 45]  # b'-'
    if base_index < 2 or base_index + 2 >= nongap.size:
        return ""
    ctx = nongap[base_index - 2 : base_index + 3].tobytes().decode("ascii", "replace").upper()
    if any(ch not in "ACGT" for ch in ctx):
        return ""
    return ctx


def locate_fast(
    chrom: str,
    pos: int,
    by_chrom: dict[str, tuple],
    stops: dict[int, int],
    reader: BlockReader,
    query_species: str,
):
    if not chrom.startswith("chr"):
        chrom = "chr" + chrom
    entry = by_chrom.get(chrom)
    if entry is None:
        return None
    starts, ends, offsets, strands = entry
    j = int(np.searchsorted(starts, pos, side="right")) - 1
    lo_k = max(j - 1, 0)
    hi_k = min(j + 3, len(starts))
    for k in range(lo_k, hi_k):
        s0 = int(starts[k])
        e0 = int(ends[k])
        if not (s0 <= pos <= e0):
            continue
        offset = int(offsets[k])
        stop = stops.get(offset, reader.size)
        rows = reader.read(offset, stop)
        human = rows.get(query_species)
        if not human:
            return None
        strand = strands[k]
        base_index = (pos - s0) if strand == "+" else (e0 - pos)
        if base_index < 0 or len(human) < base_index + 1:
            return None
        col = column_for(human, base_index)
        if col is None:
            return None
        return rows, col, human, strand, base_index
    return None


def main() -> None:
    t0 = time.time()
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
    parser.add_argument("--batch", type=int, default=64,
                        help="variants per forward+revcomp call (model sees 2*batch)")
    parser.add_argument("--shard", default="0/1",
                        help="chunk-interleaved shard i/N for multi-GPU runs (default: 0/1)")
    parser.add_argument("--shard-chunk", type=int, default=256,
                        help="contiguous sorted variants per shard chunk")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile the model (best for large panels with fixed N)")
    parser.add_argument("--legacy-eye-mask", action="store_true",
                        help="use legacy LxL RowAttention eye mask for old-weight comparison")
    parser.add_argument("--dist-scale", type=float, default=None,
                        help="fixed distance scale; default: read from checkpoint config.json")
    parser.add_argument("--mask-key-shield", action="store_true", default=None,
                        help="shield non-self [MASK] keys; default: read from checkpoint config.json")
    parser.add_argument("--deadzone-tau", type=float, default=None,
                        help="adaptive close-relative deadzone tau; default: read from checkpoint config.json")
    parser.add_argument("--species-stats", type=Path, default=None,
                        help="optional (N, D) float32 npy of genomic stats (auto-loaded from phylo/ when stats_dim>0)")
    parser.add_argument("--msa-drop", action="store_true",
                        help="CladeAxial v6 only: disable cross-clade MSA (N=1 pure sequence pass for EvoCal)")
    parser.add_argument("--neutral-alpha", type=float, default=0.0,
                        help="CladeAxial v6.1 single-pass cLLR: score = LLR_main - neutral_alpha * LLR_neutral")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    shard_id, n_shards = parse_shard(args.shard)
    species = [l.strip() for l in args.species_order.read_text().splitlines() if l.strip()]
    n_species = len(species)
    query = species.index(args.query_species)
    position_of = {name: i for i, name in enumerate(species)}

    index_df = pd.read_parquet(args.index)
    by_chrom, stops = build_chrom_index(index_df)

    variants = pd.read_parquet(args.variants).reset_index(drop=True)
    if args.limit:
        variants = variants.head(args.limit)
    label_col = "y" if "y" in variants.columns else "label"

    orig_chroms = variants["chrom"].astype(str).tolist()
    orig_pos = variants["pos"].to_numpy(dtype=np.int64)
    sel_orig_idx = chunk_interleaved_order(
        orig_chroms, orig_pos, shard_id=shard_id, n_shards=n_shards, chunk_size=args.shard_chunk
    )
    variants = variants.iloc[sel_orig_idx].reset_index(drop=True)

    pw_np = np.load(args.phylo / "pairwise.npy").astype(np.float32)
    is_v6 = is_clade_axial_checkpoint(args.model)
    device_obj = torch.device(args.device)
    ct = None
    mask_cols_t = None
    species_stats_gpu = None
    if is_v6:
        model, cfg = load_clade_axial(args.model, device_obj)
        dist_scale = float(args.dist_scale) if args.dist_scale is not None else float(cfg.get("dist_scale", DEFAULT_DIST_SCALE))
        stats_dim = int(cfg.get("stats_dim", 0))
        clade_thres = float(cfg.get("clade_thres", 0.20))
        clade_auto_ratio = float(cfg.get("clade_auto_ratio", 0.20))
        cs = build_clade_structure(pw_np, clade_thres=clade_thres, auto_ratio=clade_auto_ratio)
        sp_txt = args.phylo / "species.txt"
        nwk_p = args.phylo / "4d_tree.nwk"
        sp_names = [l.strip() for l in sp_txt.read_text().splitlines() if l.strip()] if sp_txt.is_file() else species
        fels_rates_cfg = cfg.get("fels_rates")
        fels_rates = tuple(float(r) for r in fels_rates_cfg) if fels_rates_cfg is not None else LEGACY_FELS_RATES
        ct = pack_clade_tensors(
            cs, device_obj,
            tree_nwk_path=nwk_p if nwk_p.is_file() else None,
            species_names=sp_names,
            pairwise=pw_np,
            dist_scale=dist_scale,
            fels_rates=fels_rates,
        )
        mask_cols_t = torch.from_numpy(np.where(cs.clade_id == cs.clade_id[query])[0]).to(device=device_obj, dtype=torch.long)
        if stats_dim > 0:
            st_path = args.species_stats or (args.phylo / "species_stats.npy")
            if st_path.is_file():
                st_np = np.load(st_path).astype(np.float32)
                species_stats_gpu = torch.from_numpy(st_np[query : query + 1]).to(device_obj)  # (1, D)
            else:
                print(f"WARNING: stats_dim={stats_dim} but {st_path} not found; passing zeros", flush=True)
                species_stats_gpu = torch.zeros((1, stats_dim), dtype=torch.float32, device=device_obj)
        print(
            f"[CladeAxial v6] query={args.query_species} (idx={query}) | N={n_species} -> C={cs.n_clades} "
            f"(eff_thres={cs.eff_thres:.3f}, own_clade_size={len(mask_cols_t)}, msa_drop={args.msa_drop})",
            flush=True,
        )
        pairwise = None
        mask_key_shield = False
        deadzone_tau = 0.0
    else:
        pairwise = torch.tensor(pw_np, dtype=torch.float32, device=device_obj)
        dist_scale = resolve_dist_scale(args.model, args.dist_scale)
        mask_key_shield, deadzone_tau = resolve_col_attention_flags(
            args.model, args.mask_key_shield, args.deadzone_tau
        )
        stats_dim = resolve_stats_dim(args.model)
        if stats_dim > 0:
            st_path = args.species_stats or (args.phylo / "species_stats.npy")
            if st_path.is_file():
                st_np = np.load(st_path).astype(np.float32)
                species_stats_gpu = torch.from_numpy(st_np).to(device_obj)
            else:
                print(f"WARNING: stats_dim={stats_dim} but {st_path} not found; passing zeros", flush=True)
                species_stats_gpu = torch.zeros((n_species, stats_dim), dtype=torch.float32, device=device_obj)
        arch = resolve_arch_kwargs(args.model)
        model = AxialMSA(
            n_species, args.window,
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
        load_state(args.model, model)
        model.eval().to(device_obj)
    if args.compile and args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
        if is_v6:
            model.forward_hidden = torch.compile(model.forward_hidden)  # type: ignore[method-assign]
        else:
            model = torch.compile(model, mode="default")

    half = args.window // 2
    rev_half = args.window - 1 - half
    n_var = len(variants)
    chrom_col = variants["chrom"].astype(str).tolist()
    pos_col = variants["pos"].to_numpy(dtype=np.int64).tolist()
    ref_col = variants["ref"].astype(str).str.upper().tolist()
    alt_col = variants["alt"].astype(str).str.upper().tolist()

    reader = BlockReader(args.elements)
    hits_idx: list[int] = []
    hit_mats: list[np.ndarray] = []
    refs_used = [""] * n_var
    alts_used = [""] * n_var
    ctx_5mers = [""] * n_var

    for i, (chrom, pos, ref, alt) in enumerate(zip(chrom_col, pos_col, ref_col, alt_col)):
        if (i + 1) % 10000 == 0:
            print(f"  locate {i + 1}/{n_var}  hits={len(hits_idx)} ({time.time() - t0:.1f}s)", flush=True)
        hit = locate_fast(chrom, pos, by_chrom, stops, reader, args.query_species)
        if hit is None:
            continue
        rows, col, human, strand, base_index = hit
        if strand == "-":
            ref = COMP_CHAR.get(ref, ref)
            alt = COMP_CHAR.get(alt, alt)
        if chr(human[col]).upper() != ref:
            continue
        length = len(human)
        lo = col - half
        start_col = max(0, lo)
        end_col = min(length, lo + args.window)
        dst_lo = start_col - lo
        dst_hi = end_col - lo
        matrix = np.full((args.window, n_species), GAP, dtype=np.int8)
        for name, seq_b in rows.items():
            position = position_of.get(name)
            if position is None or len(seq_b) < end_col:
                continue
            seg = np.frombuffer(seq_b, dtype=np.uint8, count=end_col - start_col, offset=start_col)
            matrix[dst_lo:dst_hi, position] = LUT[seg]
        hits_idx.append(i)
        hit_mats.append(matrix)
        refs_used[i] = ref
        alts_used[i] = alt
        ctx_5mers[i] = extract_5mer(human, base_index)
    reader.close()

    t_loc = time.time() - t0
    print(f"shard={shard_id}/{n_shards}  variants: {n_var}  locatable: {len(hits_idx)}  locate_sec={t_loc:.1f}", flush=True)

    comp_table = torch.tensor(COMP_LUT, dtype=torch.long, device=args.device)
    out_scores = np.full(n_var, np.nan, dtype=np.float64)
    has_neutral = bool(is_v6 and getattr(model, "neutral_head", None) is not None)
    out_neut = np.full(n_var, np.nan, dtype=np.float64) if has_neutral else None
    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else nullcontext()

    # Pre-stack into contiguous int8 buffer for fast slicing
    if hit_mats:
        all_mats = np.stack(hit_mats, axis=0)
        del hit_mats
        t_gpu = time.time()
        n_hits = len(hits_idx)
        for start in range(0, n_hits, args.batch):
            end = min(start + args.batch, n_hits)
            b = end - start
            batch_ids = hits_idx[start:end]
            tokens = torch.from_numpy(all_mats[start:end]).to(
                args.device, dtype=torch.long, non_blocking=True
            )
            present = (tokens != GAP).any(dim=1)
            inp = tokens.clone()
            if is_v6:
                inp[:, half, mask_cols_t] = MASK_ID
            else:
                inp[:, half, query] = MASK_ID
            # Pad the trailing partial batch under --compile so shape stays fixed at 2 * args.batch.
            b_eff = args.batch if (args.compile and b < args.batch) else b
            if b_eff != b:
                pad = b_eff - b
                inp = torch.nn.functional.pad(inp, (0, 0, 0, 0, 0, pad), value=GAP)
                present = torch.nn.functional.pad(present, (0, 0, 0, pad), value=False)
            inp_r = comp_table[inp.flip(1)]
            # Combine forward + revcomp into one model call and slice only the target coordinate.
            inp_both = torch.cat([inp, inp_r], dim=0)
            present_both = torch.cat([present, present], dim=0)
            pos_both = torch.empty(2 * b_eff, dtype=torch.long, device=args.device)
            pos_both[:b_eff] = half
            pos_both[b_eff:] = rev_half
            neut_both = None
            with torch.inference_mode(), amp_ctx:
                if is_v6:
                    tgt_ids = inp_both[:, :, query : query + 1]
                    tgt_sp = torch.full((2 * b_eff, 1), query, dtype=torch.long, device=device_obj)
                    tgt_st = species_stats_gpu.unsqueeze(0).expand(2 * b_eff, -1, -1) if species_stats_gpu is not None else None
                    tgt_mpos = (tgt_ids == MASK_ID)
                    msa_drop_t = torch.ones((2 * b_eff,), dtype=torch.bool, device=device_obj) if args.msa_drop else None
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
                        target_mask_pos=tgt_mpos,
                        target_stats=tgt_st,
                        msa_drop_mask=msa_drop_t,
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
            ref_ids = torch.tensor(
                [BASE_TO_ID.get(refs_used[i], 0) for i in batch_ids],
                dtype=torch.long, device=args.device,
            )
            alt_ids = torch.tensor(
                [BASE_TO_ID.get(alts_used[i], 0) for i in batch_ids],
                dtype=torch.long, device=args.device,
            )
            rev_ref = comp_table[ref_ids]
            rev_alt = comp_table[alt_ids]
            scores = (
                (f.gather(1, alt_ids[:, None]).squeeze(1) - f.gather(1, ref_ids[:, None]).squeeze(1))
                + (r.gather(1, rev_alt[:, None]).squeeze(1) - r.gather(1, rev_ref[:, None]).squeeze(1))
            ) * 0.5
            if neut_both is not None and out_neut is not None:
                neut_both = neut_both.float()
                nf = neut_both[:b]
                nr = neut_both[b_eff : b_eff + b]
                n_sc = (
                    (nf.gather(1, alt_ids[:, None]).squeeze(1) - nf.gather(1, ref_ids[:, None]).squeeze(1))
                    + (nr.gather(1, rev_alt[:, None]).squeeze(1) - nr.gather(1, rev_ref[:, None]).squeeze(1))
                ) * 0.5
                out_neut[batch_ids] = n_sc.cpu().numpy()
                if args.neutral_alpha != 0.0:
                    scores = scores - float(args.neutral_alpha) * n_sc
            out_scores[batch_ids] = scores.cpu().numpy()
            if (start // args.batch) % 40 == 0:
                print(f"  {end}/{n_hits} ({time.time() - t_gpu:.1f}s)", flush=True)
        print(f"gpu_sec={time.time() - t_gpu:.1f}", flush=True)

    out = variants[[c for c in ("dataset", "chrom", "pos", "ref", "alt", label_col, "consequence")
                    if c in variants.columns]].copy()
    out = out.rename(columns={label_col: "label"})
    out["score"] = out_scores
    if out_neut is not None:
        out["neutral_score"] = out_neut
    out["ref_match"] = np.isfinite(out_scores)
    out["ref_used"] = refs_used
    out["alt_used"] = alts_used
    out["context_5mer"] = ctx_5mers
    out["orig_idx"] = sel_orig_idx
    if n_shards == 1:
        out = out.sort_values("orig_idx", kind="mergesort").drop(columns=["orig_idx"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"wrote {args.out}  scored={int(np.isfinite(out_scores).sum())}  total_sec={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()

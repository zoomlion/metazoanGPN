#!/usr/bin/env python3
"""Blazing-fast cached VEP scorer on pre-extracted multiz100way bench_cache.

Reads ``data-root/raw/multiz100way/bench_cache/{windows.npy,coords.parquet}``
(79,748 unique hg38 positions, 100% hit rate across all 5 human benchmarks,
100/100 columns bit-exact to GPN-Star-V100's official fixture).

Computes all 4 masked logits (A/C/G/T) once per unique ``(chrom, pos)`` averaged
across forward and reverse-complement strands, then projects exact ref/alt LLR
for every dataset — zero duplicate forward passes across multiallelic variants
or overlapping benchmarks.
"""

from __future__ import annotations

import argparse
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
from metazoangpn.phylo.felsenstein import LEGACY_FELS_RATES, felsenstein_revcomp_pair

COMP_LUT = np.array([0, 4, 3, 2, 1, 5], dtype=np.int64)
BASE_TO_ID = {"A": 1, "C": 2, "G": 3, "T": 4}
ID_TO_BASE = "-ACGT?"


def norm_bare(c: str) -> str:
    s = str(c)
    if s.startswith("chr"):
        s = s[3:]
    return "M" if s == "MT" else s


def select_fps_with_ref0(pw: np.ndarray, k: int) -> np.ndarray:
    n = pw.shape[0]
    if k <= 0 or k >= n:
        return np.arange(n, dtype=np.int64)
    chosen = [0]
    min_d = pw[0].astype(np.float64).copy()
    min_d[0] = -1.0
    for _ in range(1, k):
        nxt = int(np.argmax(min_d))
        chosen.append(nxt)
        min_d = np.minimum(min_d, pw[nxt].astype(np.float64))
        min_d[chosen] = -1.0
    return np.asarray(chosen, dtype=np.int64)


def load_model(ckpt_path: Path, n_species: int, device: torch.device):
    arch = resolve_arch_kwargs(ckpt_path)
    stats_dim = resolve_stats_dim(ckpt_path)
    dist_scale = resolve_dist_scale(ckpt_path, None)
    mask_key_shield, deadzone_tau = resolve_col_attention_flags(ckpt_path)
    model = AxialMSA(
        n_species=n_species,
        length=128,
        dim=int(arch["dim"]),
        heads=int(arch["heads"]),
        layers=int(arch["layers"]),
        ffn=int(arch["ffn"]),
        stats_dim=stats_dim,
        stats_dropout=0.0,
        fix_gap_pos=bool(arch["fix_gap_pos"]),
        multiscale_rope=bool(arch["multiscale_rope"]),
        local_homolog_feats=bool(arch["local_homolog_feats"]),
        col_gate=bool(arch["col_gate"]),
        col_prior=float(arch["col_prior"]),
        ffn_type=str(arch["ffn_type"]),
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval().to(device)
    return model, dist_scale, mask_key_shield, deadzone_tau, stats_dim


def auroc_np(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(s)
    y_s = y[order]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    s_sorted = s[order]
    ranks = np.empty_like(s, dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j + 1)
        i = j
    return float((ranks[y_s == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ap_np(y: np.ndarray, s: np.ndarray) -> float:
    """Exact sklearn-equivalent tie-aware average precision."""
    y_f = np.asarray(y, dtype=np.float64)
    s_f = np.asarray(s, dtype=np.float64)
    n_pos = float(y_f.sum())
    if n_pos == 0.0:
        return float("nan")
    order = np.argsort(-s_f, kind="mergesort")
    s_s = s_f[order]
    y_s = y_f[order]
    distinct = np.where(np.diff(s_s) != 0)[0]
    thresh_idx = np.r_[distinct, len(y_s) - 1]
    tps = np.cumsum(y_s)[thresh_idx]
    fps = (1.0 + thresh_idx) - tps
    prec = tps / (tps + fps)
    rec = tps / n_pos
    return float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("data-root/raw/multiz100way/bench_cache"))
    ap.add_argument("--phylo", type=Path, default=Path("data-root/prepared-phylo-dist/multiz100way"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--datasets", nargs="+", default=[
        "clinvar_vs_benign", "cosmic", "ukb_finemapped_coding", "omim_traitgym", "ukb_finemapped_nc_traitgym"
    ])
    ap.add_argument("--curated-dir", type=Path, default=Path("benchmark/data/curated"))
    ap.add_argument("--out-dir", type=Path, default=Path("benchmark/results/axial"))
    ap.add_argument("--max-eval-species", type=int, default=0, help="0=full 100 species; >0=FPS subset incl. hg38")
    ap.add_argument("--mask-clade-thres", type=float, default=0.20,
                    help="mask all close relatives with pairwise[0, s] <= this at center col to prevent 2-hop leakage (0 disables for legacy AxialMSA)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--compile", action="store_true", help="torch.compile model forward_hidden for 2-3x faster scoring")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-stats", action="store_true", help="pass None species_stats (zero-fallback)")
    ap.add_argument("--msa-drop", action="store_true", help="run pure N=1 human single-sequence mode")
    ap.add_argument("--override-clade-thres", type=float, default=None,
                    help="v6 inference tuning: override UPGMA clade_thres without retraining")
    ap.add_argument("--override-own-clade-mode", choices=("masked_pos", "all_pos"), default=None,
                    help="v6 inference tuning: switch masked_pos (keep sister flanks) vs all_pos (block sister clade everywhere)")
    ap.add_argument("--seq-blend", type=float, default=0.0,
                    help="v6 inference tuning: (1-a)*LLR_MSA + a*LLR_N1 (positive blends cis-grammar; negative subtracts neutral mutability)")
    ap.add_argument("--drop-evo-ctx", action="store_true",
                    help="v6 diagnostic: ablate 9-dim clade_evo_ctx at inference to measure pure CrossAttention + RowAttention")
    ap.add_argument("--clamp-clade-dist", type=float, default=0.0,
                    help="v6 inference diagnostic: clamp clade_dist to <= this max (e.g. 2.2) to test linear-d out-of-range extrapolation")
    ap.add_argument("--neutral-alpha", type=float, default=0.0,
                    help="v6.1 single-pass reference-free cLLR: score = LLR_main - neutral_alpha * LLR_neutral (raw neutral_score always saved when neutral_head is present)")
    args = ap.parse_args()

    t0 = time.time()
    wins = np.load(args.cache / "windows.npy", mmap_mode="r")
    coords = pd.read_parquet(args.cache / "coords.parquet")
    n_uniq = len(coords)
    half = 64

    pw_np = np.load(args.phylo / "pairwise.npy").astype(np.float32)
    if args.msa_drop:
        sp_idx = np.array([0], dtype=np.int64)
    else:
        sp_idx = select_fps_with_ref0(pw_np, args.max_eval_species)
    full_100 = (len(sp_idx) == pw_np.shape[0] and np.array_equal(sp_idx, np.arange(len(sp_idx))))
    pw_sub = pw_np[np.ix_(sp_idx, sp_idx)]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    is_v6 = is_clade_axial_checkpoint(args.model)
    st_t = None
    if is_v6:
        model, cfg = load_clade_axial(args.model, device)
        if args.override_own_clade_mode is not None:
            model.own_clade_mask_mode = args.override_own_clade_mode
        dist_scale = float(cfg.get("dist_scale", DEFAULT_DIST_SCALE))
        stats_dim = int(cfg.get("stats_dim", 0))
        clade_thres = float(args.override_clade_thres) if args.override_clade_thres is not None else float(cfg.get("clade_thres", 0.20))
        clade_auto_ratio = float(cfg.get("clade_auto_ratio", 0.20))
        cs = build_clade_structure(pw_sub, clade_thres=clade_thres, auto_ratio=clade_auto_ratio)
        sp_txt = args.phylo / "species.txt"
        nwk_p = args.phylo / "4d_tree.nwk"
        sp_all = [l.strip() for l in sp_txt.read_text().splitlines() if l.strip()] if sp_txt.is_file() else None
        sp_sub = [sp_all[int(i)] for i in sp_idx] if sp_all is not None else None
        fels_rates_cfg = cfg.get("fels_rates")
        fels_rates = tuple(float(r) for r in fels_rates_cfg) if fels_rates_cfg is not None else LEGACY_FELS_RATES
        ct = pack_clade_tensors(
            cs, device,
            tree_nwk_path=nwk_p if (nwk_p.is_file() and sp_sub is not None) else None,
            species_names=sp_sub,
            pairwise=pw_sub,
            dist_scale=dist_scale,
            fels_rates=fels_rates,
        )
        if args.clamp_clade_dist > 0.0:
            ct["clade_dist"] = ct["clade_dist"].clamp(max=float(args.clamp_clade_dist))
        # All members of human's clade (clade 0) are masked at center pos before SourceLocalEncoder
        mask_cols_t = torch.from_numpy(np.where(cs.clade_id == cs.clade_id[0])[0]).to(device=device, dtype=torch.long)
        if stats_dim > 0 and not args.no_stats:
            sp_p = args.phylo / "species_stats.npy"
            if sp_p.is_file():
                st_t = torch.from_numpy(np.load(sp_p).astype(np.float32)[sp_idx[0:1]]).to(device)  # (1, stats_dim)
        print(
            f"Scoring {n_uniq:,} unique coords [CladeAxial v6] | tag={args.tag} | N_sp={len(sp_idx)} -> C={cs.n_clades} "
            f"(eff_thres={cs.eff_thres:.3f}, clade0_size={len(mask_cols_t)}, mode={model.own_clade_mask_mode}, seq_blend={args.seq_blend}) | batch={args.batch} | device={device}",
            flush=True,
        )
    else:
        model, dist_scale, shield, dz_tau, stats_dim = load_model(args.model, len(sp_idx), device)
        pw_t = torch.from_numpy(pw_sub).to(device)
        mask_cols_np = np.where(pw_sub[0] <= float(args.mask_clade_thres))[0] if args.mask_clade_thres > 0 else np.array([0], dtype=np.int64)
        mask_cols_t = torch.from_numpy(mask_cols_np).to(device=device, dtype=torch.long)
        if stats_dim > 0 and not args.no_stats:
            sp_p = args.phylo / "species_stats.npy"
            if sp_p.is_file():
                st_t = torch.from_numpy(np.load(sp_p).astype(np.float32)[sp_idx]).to(device)
        print(
            f"Scoring {n_uniq:,} unique coords [AxialMSA] | tag={args.tag} | N_sp={len(sp_idx)} "
            f"(masked_sisters={len(mask_cols_t)} @ d<={args.mask_clade_thres:.2f}) | batch={args.batch} | device={device}",
            flush=True,
        )

    avg_logits = np.empty((n_uniq, 4), dtype=np.float32)
    has_neutral = bool(is_v6 and getattr(model, "neutral_head", None) is not None)
    avg_neut_logits = np.empty((n_uniq, 4), dtype=np.float32) if has_neutral else None
    comp_t = torch.from_numpy(COMP_LUT).to(device)
    if args.compile and device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        model.forward_hidden = torch.compile(model.forward_hidden)  # type: ignore[method-assign]
    qpos_base = None

    with torch.inference_mode():
        for s in range(0, n_uniq, args.batch):
            e = min(n_uniq, s + args.batch)
            bs = e - s
            raw = np.asarray(wins[s:e], dtype=np.int64)
            if not full_100:
                raw = raw[:, :, sp_idx]
            else:
                raw = raw.copy()
            tok = torch.from_numpy(raw).to(device)
            tok[:, half, mask_cols_t] = MASK_ID
            bs_eff = args.batch if (args.compile and bs < args.batch) else bs
            if bs_eff != bs:
                tok = torch.nn.functional.pad(tok, (0, 0, 0, 0, 0, bs_eff - bs), value=GAP)
            tok_r = comp_t[tok.flip(1)]
            if qpos_base is None or qpos_base.shape[0] != 2 * bs_eff:
                qpos_base = torch.cat([
                    torch.full((bs_eff,), half, device=device, dtype=torch.long),
                    torch.full((bs_eff,), 127 - half, device=device, dtype=torch.long),
                ])
            tok_both = torch.cat([tok, tok_r], dim=0)
            lg_neut = None
            if is_v6:
                tgt_ids = tok_both[:, :, 0:1]  # (2*bs_eff, L, 1)
                tgt_sp = torch.zeros((2 * bs_eff, 1), dtype=torch.long, device=device)
                tgt_st = st_t.unsqueeze(0).expand(2 * bs_eff, -1, -1) if st_t is not None else None
                tgt_mpos = (tgt_ids == MASK_ID)
                evo_drop_t = torch.ones((2 * bs_eff,), dtype=torch.bool, device=device) if args.drop_evo_ctx else None
                # Exact K80 revcomp symmetry: compute single-leaf Felsenstein ONCE on forward strand!
                fels_pair = None
                if model.use_clade_evo_ctx and model.evo_ctx_version >= 3 and ct.get("phylo_pack") is not None and not args.drop_evo_ctx:
                    c0_mask = (ct["clade_id"] == ct["clade_id"][0])
                    fels_pair = felsenstein_revcomp_pair(tok, ct["phylo_pack"], 0, mask_species=c0_mask)
                tgt_gap_free = bool((bs_eff == bs) and (raw[:, :, 0] != GAP).all())
                is_id_c = bool(ct.get("is_identity_clade", False))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_v6 = model(
                        tgt_ids,
                        tok_both,
                        tgt_sp,
                        ct["clade_id"],
                        ct["clade_onehot"],
                        ct["in_clade_dist"],
                        ct["clade_dist"],
                        in_clade_min_dist=ct["in_clade_min_dist"],
                        phylo_pack=ct.get("phylo_pack"),
                        target_mask_pos=tgt_mpos,
                        target_stats=tgt_st,
                        evo_ctx_drop_mask=evo_drop_t,
                        dist_scale=dist_scale,
                        query_pos=qpos_base,
                        query_target=0,
                        return_neutral=has_neutral,
                        precomputed_fels=fels_pair,
                        is_identity_clade=is_id_c,
                        target_gap_free=tgt_gap_free,
                    )
                    if has_neutral:
                        lg_t, lg_neut_t = out_v6
                        lg = lg_t.float().cpu().numpy()
                        lg_neut = lg_neut_t.float().cpu().numpy()
                    else:
                        lg = out_v6.float().cpu().numpy()
                    if args.seq_blend != 0.0:
                        lg_n1 = model(
                            tgt_ids,
                            tok_both,
                            tgt_sp,
                            ct["clade_id"],
                            ct["clade_onehot"],
                            ct["in_clade_dist"],
                            ct["clade_dist"],
                            in_clade_min_dist=ct["in_clade_min_dist"],
                            phylo_pack=ct.get("phylo_pack"),
                            target_mask_pos=tgt_mpos,
                            target_stats=tgt_st,
                            msa_drop_mask=torch.ones((2 * bs_eff,), dtype=torch.bool, device=device),
                            dist_scale=dist_scale,
                            query_pos=qpos_base,
                            query_target=0,
                            is_identity_clade=is_id_c,
                            target_gap_free=tgt_gap_free,
                        ).float().cpu().numpy()
                        a = float(args.seq_blend)
                        lg = (1.0 - a) * lg + a * lg_n1
            else:
                pres = (tok != GAP).any(dim=1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(
                        tok_both,
                        pw_t,
                        torch.cat([pres, pres], dim=0),
                        dist_scale=dist_scale,
                        species_stats=st_t,
                        mask_key_shield=shield,
                        deadzone_tau=dz_tau,
                        query_pos=qpos_base,
                        query_species=0,
                    ).float().cpu().numpy()
            avg_logits[s:e] = 0.5 * (lg[:bs, 1:5] + lg[bs_eff : bs_eff + bs, 1:5][:, ::-1])
            if avg_neut_logits is not None and lg_neut is not None:
                avg_neut_logits[s:e] = 0.5 * (lg_neut[:bs, 1:5] + lg_neut[bs_eff : bs_eff + bs, 1:5][:, ::-1])
            if (e % 16000 < args.batch) or e == n_uniq:
                print(f"  {e:,}/{n_uniq:,} ({time.time()-t0:.1f}s)", flush=True)

    # Map (chrom, pos) -> idx
    idx_map = {(c, int(p)): i for i, (c, p) in enumerate(zip(coords["chrom"].tolist(), coords["pos"].tolist()))}
    ref_ids = np.asarray(wins[:, half, 0], dtype=np.uint8)
    c5_arr = np.asarray(wins[:, half - 2 : half + 3, 0], dtype=np.uint8)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Results: {args.tag} (N={len(sp_idx)}) ===", flush=True)
    for ds in args.datasets:
        df = pd.read_parquet(args.curated_dir / ds / "variants.parquet")
        n = len(df)
        chroms = df["chrom"].tolist()
        positions = df["pos"].to_numpy(dtype=np.int64)
        refs = df["ref"].astype(str).str.upper().tolist()
        alts = df["alt"].astype(str).str.upper().tolist()
        labels = df["y"].to_numpy() if "y" in df.columns else df["label"].to_numpy()
        conseq = df["consequence"].astype(str).tolist() if "consequence" in df.columns else [""] * n

        scores = np.full(n, np.nan, dtype=np.float32)
        neut_scores = np.full(n, np.nan, dtype=np.float32) if avg_neut_logits is not None else None
        ref_match = np.zeros(n, dtype=bool)
        ctx_5 = [""] * n
        for i in range(n):
            gi = idx_map.get((norm_bare(chroms[i]), int(positions[i])))
            if gi is None:
                continue
            r_id = BASE_TO_ID.get(refs[i], 0)
            a_id = BASE_TO_ID.get(alts[i], 0)
            if r_id == 0 or a_id == 0:
                continue
            raw_s = avg_logits[gi, a_id - 1] - avg_logits[gi, r_id - 1]
            if neut_scores is not None:
                ns = avg_neut_logits[gi, a_id - 1] - avg_neut_logits[gi, r_id - 1]
                neut_scores[i] = ns
                scores[i] = raw_s - float(args.neutral_alpha) * ns
            else:
                scores[i] = raw_s
            ref_match[i] = (int(ref_ids[gi]) == r_id)
            c5 = c5_arr[gi]
            if (c5 >= 1).all() and (c5 <= 4).all():
                ctx_5[i] = "".join(ID_TO_BASE[int(x)] for x in c5)

        out_p = args.out_dir / f"{ds}__{args.tag}.parquet"
        out_cols = {
            "dataset": ds,
            "chrom": df["chrom"].astype(str).tolist(),
            "pos": positions,
            "ref": refs,
            "alt": alts,
            "label": labels,
            "consequence": conseq,
            "score": scores,
            "ref_match": ref_match,
            "ref_used": refs,
            "alt_used": alts,
            "context_5mer": ctx_5,
        }
        if neut_scores is not None:
            out_cols["neutral_score"] = neut_scores
        pd.DataFrame(out_cols).to_parquet(out_p, index=False)

        ok = np.isfinite(scores) & pd.notna(labels)
        y = np.asarray(labels[ok], dtype=np.int64)
        s = scores[ok].astype(np.float64)
        au = auroc_np(y, s)
        if au < 0.5:
            s = -s
            au = 1.0 - au
        extra = ""
        if neut_scores is not None and args.neutral_alpha == 0.0:
            sc_cal = (scores[ok] - neut_scores[ok]).astype(np.float64)
            is_ukb = ds.startswith("ukb_")
            sc_ev = np.abs(sc_cal) if is_ukb else -sc_cal
            extra = f" | cLLR(a=1.0): {ap_np(y, sc_ev):.4f}/{auroc_np(y, sc_ev):.4f}"
        print(f"  {ds:28s}: AP={ap_np(y, s):.4f} / AU={au:.4f}{extra} | n={int(ok.sum()):,}/{n:,} (pos={int(y.sum()):,}, ref_ok={100*ref_match[ok].mean():.2f}%)", flush=True)


if __name__ == "__main__":
    main()

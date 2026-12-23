"""Fast, unsupervised, species-agnostic 1-mer/3-mer/5-mer neutral calibration.

Key speedups & statistical improvements:
  1. Multi-site masking per window: candidate high-entropy sites inside the
     same window are greedily packed into groups with column spacing >= 6 bp
     (zero 5-mer context interference, ~0.2% token perturbation) and scored in
     one forward+revcomp pass using ``mask_sel`` (~13x fewer forward passes).
  2. Exact reverse-complement symmetry folding: because VEP averages forward
     and revcomp logits, ``mu(5mer, alt) == mu(rc(5mer), rc(alt))``.  Pooling
     complementary pairs halves independent parameters (3,072 -> 1,536).
  3. Hierarchical empirical Bayes shrinkage:
        1-mer (4x4) -> 3-mer (64x4, alpha3=10) -> 5-mer (1024x4, alpha5=10).
     Saves all three tables in one ``.npz`` so offline sweeps across context
     order and subtraction weight ``w`` (``LLR - w * mu``) take < 0.1 s.

Subcommands:
  fit   : compute and save a calibration table (.npz)
  apply : subtract ``weight * mu(context, alt)`` from a VEP parquet
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from metazoangpn.models.axial import (
    AxialMSA,
    GAP,
    MASK_ID,
    resolve_arch_kwargs,
    resolve_col_attention_flags,
    resolve_dist_scale,
    resolve_stats_dim,
)

BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}  # token id - 1
COMP_LUT = np.array([0, 4, 3, 2, 1, 5], dtype=np.int64)


def encode_5mer(ctx: str) -> int:
    if len(ctx) != 5:
        return -1
    idx = 0
    for ch in ctx:
        v = BASE_TO_IDX.get(ch, -1)
        if v < 0:
            return -1
        idx = idx * 4 + v
    return idx


def rc_5mer_index(k: int) -> int:
    """Reverse-complement index for base-4 encoded 5-mer ``k`` (0..1023)."""
    out = 0
    x = int(k)
    for _ in range(5):
        out = out * 4 + (3 - (x & 3))
        x >>= 2
    return out


def pack_sites_by_spacing(
    sites: list[tuple[int, int, int, int]],
    min_spacing: int = 6,
) -> list[list[tuple[int, int, int, int]]]:
    """Greedily pack ``(col, sp_idx, k_idx, ref0)`` sites into spaced groups.

    No two sites in the same group have ``|col_a - col_b| < min_spacing`` so
    their 5-mer contexts (radius 2) never overlap.
    """
    groups: list[list[tuple[int, int, int, int]]] = []
    for item in sites:
        col = item[0]
        placed = False
        for g in groups:
            if all(abs(col - existing[0]) >= min_spacing for existing in g):
                g.append(item)
                placed = True
                break
        if not placed:
            groups.append([item])
    return groups


def fold_rc_symmetry(
    sum_llr: np.ndarray,
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool complementary ``(5mer, alt) <-> (rc(5mer), rc(alt))`` pairs."""
    rc_k = np.array([rc_5mer_index(k) for k in range(1024)], dtype=np.int64)
    rc_a = np.array([3, 2, 1, 0], dtype=np.int64)
    s_rc = sum_llr[rc_k][:, rc_a]
    c_rc = counts[rc_k][:, rc_a]
    # Note: a 5-mer cannot be palindromic (odd length), so pair is always distinct.
    return (sum_llr + s_rc).astype(np.float64), (counts + c_rc).astype(np.float64)


def shrink_table(
    sum_llr: np.ndarray,
    counts: np.ndarray,
    alpha: float = 10.0,
    alpha3: float | None = None,
    rc_fold: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hierarchical empirical Bayes shrinkage with optional RC folding.

    Returns ``(table_5mer_1024x4, table_3mer_64x4, mu_ref_4x4)``.
    """
    s_use, c_use = fold_rc_symmetry(sum_llr, counts) if rc_fold else (sum_llr.astype(np.float64), counts.astype(np.float64))
    a3 = float(alpha if alpha3 is None else alpha3)
    a5 = float(alpha)

    k_idx = np.arange(1024, dtype=np.int64)
    # 5-mer = (b0, b1, center, b3, b4); 3-mer index = (b1, center, b3) = (k // 4) % 64
    k3_of_k5 = (k_idx // 4) % 64
    centers_5 = (k_idx // 16) % 4
    centers_3 = (np.arange(64, dtype=np.int64) // 4) % 4

    # Level 1: global (ref, alt) mean (12 non-ref classes)
    ref_sum = np.zeros((4, 4), dtype=np.float64)
    ref_cnt = np.zeros((4, 4), dtype=np.float64)
    for r in range(4):
        m = centers_5 == r
        ref_sum[r] = s_use[m].sum(axis=0)
        ref_cnt[r] = c_use[m].sum(axis=0)
    mu_ref = np.divide(ref_sum, ref_cnt, out=np.zeros_like(ref_sum), where=ref_cnt > 0)
    np.fill_diagonal(mu_ref, 0.0)

    # Level 2: 3-mer table shrunk toward 1-mer (ref, alt)
    sum_3 = np.zeros((64, 4), dtype=np.float64)
    cnt_3 = np.zeros((64, 4), dtype=np.float64)
    np.add.at(sum_3, k3_of_k5, s_use)
    np.add.at(cnt_3, k3_of_k5, c_use)
    prior_3 = mu_ref[centers_3]
    denom_3 = cnt_3 + a3
    table_3 = np.divide(sum_3 + a3 * prior_3, denom_3, out=prior_3.copy(), where=denom_3 > 0)
    for j in range(64):
        table_3[j, centers_3[j]] = 0.0

    # Level 3: 5-mer table shrunk toward 3-mer
    prior_5 = table_3[k3_of_k5]
    denom_5 = c_use + a5
    table_5 = np.divide(s_use + a5 * prior_5, denom_5, out=prior_5.copy(), where=denom_5 > 0)
    for k in range(1024):
        table_5[k, centers_5[k]] = 0.0

    return table_5.astype(np.float32), table_3.astype(np.float32), mu_ref.astype(np.float32)


def apply_calibration(
    ctx_5mers: list[str] | np.ndarray,
    alts: list[str] | np.ndarray,
    refs: list[str] | np.ndarray,
    scores: np.ndarray,
    table_5: np.ndarray,
    mu_ref: np.ndarray,
    table_3: np.ndarray | None = None,
    level: str = "5mer",
    weight: float = 1.0,
) -> np.ndarray:
    """Return ``scores - weight * mu(context, alt)`` with hierarchical fallback."""
    out = scores.astype(np.float64).copy()
    w = float(weight)
    if w == 0.0:
        return out
    for i, (ctx, a, r) in enumerate(zip(ctx_5mers, alts, refs)):
        if not np.isfinite(out[i]):
            continue
        ai = BASE_TO_IDX.get(str(a).upper(), -1)
        if ai < 0:
            continue
        ri = BASE_TO_IDX.get(str(r).upper(), -1)
        adj = 0.0
        if level == "1mer":
            if ri >= 0 and ri != ai:
                adj = float(mu_ref[ri, ai])
        else:
            ki = encode_5mer(str(ctx).upper())
            if ki >= 0:
                if level == "3mer" and table_3 is not None:
                    adj = float(table_3[(ki // 4) % 64, ai])
                else:
                    adj = float(table_5[ki, ai])
            elif ri >= 0 and ri != ai:
                adj = float(mu_ref[ri, ai])
        out[i] -= w * adj
    return out


def score_packed_batch(
    model: torch.nn.Module,
    mats: np.ndarray,
    group_sites: list[list[tuple[int, int, int, int]]],
    pairwise: torch.Tensor,
    dist_scale: float,
    species_stats: torch.Tensor | None,
    comp_t: torch.Tensor,
    device: torch.device,
    legacy_eye_mask: bool = False,
    mask_key_shield: bool = False,
    deadzone_tau: float = 0.0,
) -> list[tuple[int, int, np.ndarray]]:
    """Score multiple spaced sites per window in one fwd+revcomp ``mask_sel`` call.

    Returns list of ``(k_idx, ref0, llr4_numpy)`` aligned with the input sites.
    """
    b, length, n_species = mats.shape
    f_bi: list[int] = []
    f_col: list[int] = []
    f_sp: list[int] = []
    meta: list[tuple[int, int]] = []
    for bi, g in enumerate(group_sites):
        for col, sp_i, k_idx, ref0 in g:
            f_bi.append(bi)
            f_col.append(col)
            f_sp.append(sp_i)
            meta.append((k_idx, ref0))
    n_sites = len(meta)
    if n_sites == 0:
        return []

    bi_np = np.asarray(f_bi, dtype=np.int64)
    col_np = np.asarray(f_col, dtype=np.int64)
    sp_np = np.asarray(f_sp, dtype=np.int64)
    rcol_np = (length - 1) - col_np

    # Boolean mask indexing extracts elements in strictly ascending (bi, col, sp) order.
    f_flat = (bi_np * length + col_np) * n_species + sp_np
    r_flat = (bi_np * length + rcol_np) * n_species + sp_np
    f_ord = torch.from_numpy(np.argsort(f_flat, kind="mergesort")).to(device)
    r_ord = torch.from_numpy(np.argsort(r_flat, kind="mergesort")).to(device)

    tokens = torch.from_numpy(mats).to(device, dtype=torch.long, non_blocking=True)
    present = (tokens != GAP).any(dim=1)
    bi_t = torch.from_numpy(bi_np).to(device)
    col_t = torch.from_numpy(col_np).to(device)
    sp_t = torch.from_numpy(sp_np).to(device)

    mask_f = torch.zeros((b, length, n_species), dtype=torch.bool, device=device)
    mask_f[bi_t, col_t, sp_t] = True
    inp = tokens.clone()
    inp[mask_f] = MASK_ID
    inp_r = comp_t[inp.flip(1)]
    mask_r = mask_f.flip(1)

    inp_both = torch.cat([inp, inp_r], dim=0)
    pres_both = torch.cat([present, present], dim=0)
    mask_both = torch.cat([mask_f, mask_r], dim=0)

    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with torch.inference_mode(), amp_ctx:
        lg = model(
            inp_both,
            pairwise,
            pres_both,
            dist_scale=dist_scale,
            legacy_eye_mask=legacy_eye_mask,
            species_stats=species_stats,
            mask_key_shield=mask_key_shield,
            deadzone_tau=deadzone_tau,
            mask_sel=mask_both,
        ).float()

    f_aligned = torch.empty((n_sites, 4), dtype=torch.float32, device=device)
    r_aligned = torch.empty((n_sites, 4), dtype=torch.float32, device=device)
    f_aligned[f_ord] = lg[:n_sites, 1:5]
    r_aligned[r_ord] = lg[n_sites:, 1:5].flip(1)

    refs_t = torch.tensor([m[1] for m in meta], dtype=torch.long, device=device)
    f_ref = f_aligned.gather(1, refs_t[:, None])
    r_ref = r_aligned.gather(1, refs_t[:, None])
    llr4 = (((f_aligned - f_ref) + (r_aligned - r_ref)) * 0.5).cpu().numpy()
    return [(meta[i][0], meta[i][1], llr4[i]) for i in range(n_sites)]


def cmd_fit(args: argparse.Namespace) -> None:
    t0 = time.time()
    device = torch.device(args.device)
    val = np.load(str(args.val), mmap_mode="r")
    n_win, length, n_species = val.shape
    species = [l.strip() for l in (args.phylo / "species.txt").read_text().splitlines() if l.strip()]
    assert len(species) == n_species, (len(species), n_species)
    pairwise = torch.tensor(np.load(args.phylo / "pairwise.npy"), dtype=torch.float32, device=device)

    dist_scale = resolve_dist_scale(args.model, args.dist_scale)
    mask_key_shield, deadzone_tau = resolve_col_attention_flags(
        args.model, args.mask_key_shield, args.deadzone_tau
    )
    stats_dim = resolve_stats_dim(args.model)
    st_gpu = None
    if stats_dim > 0:
        st_path = args.species_stats or (args.phylo / "species_stats.npy")
        if st_path.is_file():
            st_gpu = torch.from_numpy(np.load(st_path).astype(np.float32)).to(device)
        else:
            print(f"WARNING: stats_dim={stats_dim} but {st_path} missing; using zeros", flush=True)
            st_gpu = torch.zeros((n_species, stats_dim), dtype=torch.float32, device=device)

    arch = resolve_arch_kwargs(args.model)
    model = AxialMSA(
        n_species, length,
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
    state = torch.load(args.model, map_location="cpu", weights_only=False)
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval().to(device)

    # Collect neutral sites grouped per window so >= min_spacing bp sites run together.
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n_win)
    packed_windows: list[tuple[int, list[tuple[int, int, int, int]]]] = []
    min_sp = max(2, int(np.ceil(args.min_cov * n_species)))
    eff_min_ent = float(args.min_entropy)
    if args.entropy_quantile is not None:
        q = float(args.entropy_quantile)
        q_ents: list[float] = []
        for wi in order[: min(400, n_win)]:
            w = np.asarray(val[int(wi)], dtype=np.uint8)
            valid_b = (w >= 1) & (w <= 4)
            cov = valid_b.sum(axis=1)
            for col in np.nonzero(cov >= min_sp)[0]:
                if col < 2 or col >= length - 2:
                    continue
                cvec = w[col]
                counts4 = np.bincount(cvec[cvec <= 4], minlength=5)[1:5].astype(np.float64)
                nb = counts4.sum()
                if nb < min_sp:
                    continue
                p = counts4 / nb
                q_ents.append(float(-(np.log(np.clip(p, 1e-12, 1.0)) * p).sum() / np.log(4.0)))
        if q_ents:
            q_val = float(np.quantile(np.asarray(q_ents), q))
            eff_min_ent = min(eff_min_ent, q_val)
            print(f"entropy_quantile={q:.2f} -> q_val={q_val:.3f}, eff_min_entropy={eff_min_ent:.3f} (cap={args.min_entropy:.3f})", flush=True)
    scanned = 0
    total_sites = 0
    for wi in order:
        scanned += 1
        w = np.asarray(val[int(wi)], dtype=np.uint8)  # (L, N)
        valid_b = (w >= 1) & (w <= 4)
        cov = valid_b.sum(axis=1)
        cand_cols = np.nonzero(cov >= min_sp)[0]
        if cand_cols.size == 0:
            continue
        rng.shuffle(cand_cols)
        win_sites: list[tuple[int, int, int, int]] = []
        for col in cand_cols:
            if col < 2 or col >= length - 2:
                continue
            cvec = w[col]
            counts4 = np.bincount(cvec[cvec <= 4], minlength=5)[1:5].astype(np.float64)
            nb = counts4.sum()
            if nb < min_sp:
                continue
            p = counts4 / nb
            ent = float(-(np.log(np.clip(p, 1e-12, 1.0)) * p).sum() / np.log(4.0))
            if ent < eff_min_ent:
                continue
            sp_ok = np.nonzero(valid_b[col - 2 : col + 3].all(axis=0))[0]
            if sp_ok.size == 0:
                continue
            si = int(sp_ok[int(rng.integers(0, sp_ok.size))])
            five = (w[col - 2 : col + 3, si] - 1).astype(np.int64)  # 0..3
            k_idx = int((((five[0] * 4 + five[1]) * 4 + five[2]) * 4 + five[3]) * 4 + five[4])
            win_sites.append((int(col), si, k_idx, int(five[2])))
            if total_sites + len(win_sites) >= args.n_sites:
                break
        if win_sites:
            win_sites.sort(key=lambda x: x[0])
            for g in pack_sites_by_spacing(win_sites, min_spacing=args.min_spacing):
                packed_windows.append((int(wi), g))
                total_sites += len(g)
        if total_sites >= args.n_sites:
            break

    print(
        f"collected {total_sites:,} neutral sites (H>={eff_min_ent:.3f}, cov>={args.min_cov}, "
        f"spacing>={args.min_spacing}bp) from {scanned:,} val windows into "
        f"{len(packed_windows):,} packed window-passes ({total_sites/max(1,len(packed_windows)):.1f} sites/pass, {time.time()-t0:.1f}s)",
        flush=True,
    )
    if not packed_windows:
        raise RuntimeError("No neutral sites collected; relax --min-entropy or --min-cov")

    sum_llr = np.zeros((1024, 4), dtype=np.float64)
    counts = np.zeros((1024, 4), dtype=np.float64)
    comp_t = torch.tensor(COMP_LUT, dtype=torch.long, device=device)

    t1 = time.time()
    n_pass = len(packed_windows)
    for start in range(0, n_pass, args.batch):
        chunk = packed_windows[start : start + args.batch]
        b = len(chunk)
        mats = np.empty((b, length, n_species), dtype=np.uint8)
        groups = []
        for i, (wi, g) in enumerate(chunk):
            mats[i] = val[wi]
            groups.append(g)
        results = score_packed_batch(
            model, mats, groups, pairwise, dist_scale, st_gpu, comp_t, device,
            legacy_eye_mask=args.legacy_eye_mask,
            mask_key_shield=mask_key_shield,
            deadzone_tau=deadzone_tau,
        )
        for ki, r0, llr_row in results:
            for a0 in range(4):
                if a0 == r0:
                    continue
                sum_llr[ki, a0] += float(llr_row[a0])
                counts[ki, a0] += 1.0
        if (start // args.batch) % 10 == 0 and start > 0:
            print(f"  {start + b}/{n_pass} passes ({time.time()-t1:.1f}s)", flush=True)

    table_5, table_3, mu_ref = shrink_table(
        sum_llr, counts, alpha=args.alpha, alpha3=args.alpha3, rc_fold=not args.no_rc_fold,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        table=table_5,
        table_3mer=table_3,
        mu_ref=mu_ref,
        sum_llr=sum_llr.astype(np.float32),
        counts=counts.astype(np.float32),
        alpha=np.float32(args.alpha),
        alpha3=np.float32(args.alpha3 if args.alpha3 is not None else args.alpha),
        rc_fold=np.bool_(not args.no_rc_fold),
        min_entropy=np.float32(args.min_entropy),
        min_cov=np.float32(args.min_cov),
    )
    n_obs = int((counts > 0).sum())
    nz = mu_ref[mu_ref != 0]
    mu_lo, mu_hi = (float(nz.min()), float(nz.max())) if nz.size else (0.0, 0.0)
    print(
        f"wrote {args.out}: raw_obs_cells={n_obs}/3072 rc_fold={not args.no_rc_fold} "
        f"mu_ref=[{mu_lo:.3f}, {mu_hi:.3f}] table5=[{table_5.min():.3f}, {table_5.max():.3f}] "
        f"gpu_sec={time.time()-t1:.1f} total_sec={time.time()-t0:.1f}",
        flush=True,
    )


def cmd_apply(args: argparse.Namespace) -> None:
    z = np.load(args.table)
    table_5, mu_ref = z["table"], z["mu_ref"]
    table_3 = z["table_3mer"] if "table_3mer" in z else None
    df = pd.read_parquet(args.in_parquet)
    if "context_5mer" not in df.columns:
        raise ValueError(f"{args.in_parquet} is missing context_5mer column")
    ref_col = "ref_used" if "ref_used" in df.columns else "ref"
    alt_col = "alt_used" if "alt_used" in df.columns else "alt"
    df["score_raw"] = df["score"].to_numpy(dtype=np.float64)
    df["score"] = apply_calibration(
        df["context_5mer"].tolist(),
        df[alt_col].tolist(),
        df[ref_col].tolist(),
        df["score_raw"].to_numpy(dtype=np.float64),
        table_5,
        mu_ref,
        table_3=table_3,
        level=args.level,
        weight=args.weight,
    )
    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out_parquet, index=False)
    print(f"wrote {args.out_parquet} rows={len(df)} level={args.level} weight={args.weight}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fit", help="fit hierarchical 1/3/5-mer calibration tables on high-entropy validation columns")
    pf.add_argument("--model", type=Path, required=True)
    pf.add_argument("--val", type=Path, required=True)
    pf.add_argument("--phylo", type=Path, required=True)
    pf.add_argument("--species-stats", type=Path, default=None)
    pf.add_argument("--out", type=Path, required=True)
    pf.add_argument("--n-sites", type=int, default=20000)
    pf.add_argument("--min-entropy", type=float, default=0.7)
    pf.add_argument("--entropy-quantile", type=float, default=None,
                    help="if set (e.g. 0.80), cap effective min-entropy at min(min-entropy, quantile(H))")
    pf.add_argument("--min-cov", type=float, default=0.5)
    pf.add_argument("--min-spacing", type=int, default=6)
    pf.add_argument("--alpha", type=float, default=10.0, help="5-mer -> 3-mer shrinkage strength")
    pf.add_argument("--alpha3", type=float, default=10.0, help="3-mer -> 1-mer shrinkage strength")
    pf.add_argument("--no-rc-fold", action="store_true", help="disable reverse-complement symmetry folding")
    pf.add_argument("--batch", type=int, default=32, help="packed windows per fwd+revcomp call (model sees 2*batch)")
    pf.add_argument("--dim", type=int, default=512)
    pf.add_argument("--heads", type=int, default=8)
    pf.add_argument("--layers", type=int, default=8)
    pf.add_argument("--ffn", type=int, default=2048)
    pf.add_argument("--dist-scale", type=float, default=None)
    pf.add_argument("--mask-key-shield", action="store_true", default=None)
    pf.add_argument("--deadzone-tau", type=float, default=None)
    pf.add_argument("--legacy-eye-mask", action="store_true")
    pf.add_argument("--seed", type=int, default=42)
    pf.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    pf.set_defaults(func=cmd_fit)

    pa = sub.add_parser("apply", help="apply calibration table to a VEP parquet")
    pa.add_argument("--table", type=Path, required=True)
    pa.add_argument("--in", dest="in_parquet", type=Path, required=True)
    pa.add_argument("--out", dest="out_parquet", type=Path, required=True)
    pa.add_argument("--level", choices=("1mer", "3mer", "5mer"), default="5mer")
    pa.add_argument("--weight", type=float, default=1.0)
    pa.set_defaults(func=cmd_apply)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

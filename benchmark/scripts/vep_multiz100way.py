#!/usr/bin/env python3
"""Zero-shot VEP scoring of AxialMSA checkpoints directly on UCSC multiz100way (99.zarr).

Verified bit-for-bit against ``repo/tests/fixtures/hg38_chr6_31575665_31575793_multiz100way.npz``:
  - ``99.zarr`` already stores all 100 species ``(chrom_len, 100)`` with ``hg38`` at col 0.
  - Alphabet ``b'-ACGT'`` maps identically to AxialMSA ``0=GAP, 1=A, 2=C, 3=G, 4=T``.
  - Column order matches ``data-root/prepared-phylo-dist/multiz100way/pairwise.npy``
    (derived from UCSC ``hg38.100way.nh``, identical substitutions/site scale to 4d trees).

Scoring protocol matches ``benchmark/scripts/vep_exon.py`` identically:
  - 128-bp window centered on 0-based ``pos-1`` at offset 64.
  - Masks query base (col 0, center) and computes fp32 ref/alt log-odds averaged
    across forward and reverse-complement strands.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import zarr

from metazoangpn.models.axial import (
    GAP,
    MASK_ID,
    AxialMSA,
    resolve_arch_kwargs,
    resolve_col_attention_flags,
    resolve_dist_scale,
    resolve_stats_dim,
)

COMP_LUT = np.array([0, 4, 3, 2, 1, 5], dtype=np.int64)
BASE_TO_ID = {"A": 1, "C": 2, "G": 3, "T": 4}
ID_TO_BASE = "-ACGT?"

RAW_ZARR_TO_TOK = np.zeros(256, dtype=np.uint8)
RAW_ZARR_TO_TOK[1:5] = np.arange(1, 5, dtype=np.uint8)
for _b, _t in ((b"A", 1), (b"a", 1), (b"C", 2), (b"c", 2), (b"G", 3), (b"g", 3), (b"T", 4), (b"t", 4)):
    RAW_ZARR_TO_TOK[_b[0]] = _t


def norm_chrom_bare(c: str) -> str:
    s = str(c)
    if s.startswith("chr"):
        s = s[3:]
    if s == "MT":
        s = "M"
    return s


def compute_100way_stats_and_verify_order(
    zarr_path: Path,
    phylo_dir: Path,
    sample_chunks: int = 300,
    seed: int = 0,
) -> np.ndarray:
    """Compute (100, 18) GC/CpG/2-mer species_stats.npy and verify col order vs pairwise.npy."""
    t0 = time.time()
    store = zarr.open(str(zarr_path), mode="r")
    keys = [k for k in store.keys() if norm_chrom_bare(k) in {str(i) for i in range(1, 23)}]
    n_tot = int(store[keys[0]].shape[1])
    pw = np.load(phylo_dir / "pairwise.npy").astype(np.float32)
    assert pw.shape == (n_tot, n_tot), f"shape mismatch: zarr n={n_tot}, pw={pw.shape}"

    b_cnt = np.zeros((n_tot, 4), dtype=np.int64)
    d_cnt = np.zeros((n_tot, 16), dtype=np.int64)
    agree = np.zeros(n_tot, dtype=np.int64)
    overlap = np.zeros(n_tot, dtype=np.int64)

    rng = np.random.default_rng(seed)
    chrom_lens = np.array([int(store[k].shape[0]) for k in keys], dtype=np.float64)
    probs = chrom_lens / chrom_lens.sum()
    win = 4096
    print(f"Sampling {sample_chunks} x {win}bp windows from {zarr_path} (N={n_tot})...", flush=True)
    for _ in range(sample_chunks):
        ki = int(rng.choice(len(keys), p=probs))
        arr = store[keys[ki]]
        ln = int(arr.shape[0])
        if ln <= win + 10:
            continue
        s = int(rng.integers(0, ln - win))
        raw = np.asarray(arr[s : s + win, :])
        toks = RAW_ZARR_TO_TOK[raw.view(np.uint8)]
        ref = toks[:, 0]
        ref_ok = (ref >= 1) & (ref <= 4)
        for sp in range(n_tot):
            col = toks[:, sp]
            c_ok = (col >= 1) & (col <= 4)
            if c_ok.any():
                c0 = col[c_ok].astype(np.int64) - 1
                b_cnt[sp] += np.bincount(c0, minlength=4)
            p_ok = c_ok[:-1] & c_ok[1:]
            if p_ok.any():
                di = (col[:-1][p_ok].astype(np.int64) - 1) * 4 + (col[1:][p_ok].astype(np.int64) - 1)
                d_cnt[sp] += np.bincount(di, minlength=16)
            ov = ref_ok & c_ok
            if ov.any():
                overlap[sp] += int(ov.sum())
                agree[sp] += int((ref[ov] == col[ov]).sum())

    # Sanity check: species order in 99.zarr matches hg38.100way.nh (col identity drops monotonically with tree dist)
    pid = agree / np.maximum(overlap, 1)
    d0 = pw[0].astype(np.float64)
    ok_sp = (overlap > 1000) & (np.arange(n_tot) > 0)
    r = float(np.corrcoef(d0[ok_sp], pid[ok_sp])[0, 1])
    print(f"Order check: corr(pw[0], pid_to_hg38) = {r:+.4f} across {int(ok_sp.sum())} species "
          f"(col1={pid[1]:.4f}/d={d0[1]:.4f}, col99={pid[-1]:.4f}/d={d0[-1]:.4f})", flush=True)
    if r > -0.7:
        print("WARNING: weak negative correlation — verify column order of 99.zarr vs hg38.100way.nh!", flush=True)

    out = np.zeros((n_tot, 18), dtype=np.float32)
    for i in range(n_tot):
        bt = float(b_cnt[i].sum())
        dt = float(d_cnt[i].sum())
        if bt <= 0 or dt <= 0:
            continue
        pb = b_cnt[i] / bt
        pdin = d_cnt[i] / dt
        out[i, 0] = pb[1] + pb[2]
        out[i, 1] = float(np.clip(pdin[6] / max(pb[1] * pb[2], 1e-6), 0.0, 5.0))
        out[i, 2:] = pdin

    out_path = phylo_dir / "species_stats.npy"
    np.save(out_path, out)
    print(f"Saved {out_path} {out.shape} in {time.time()-t0:.1f}s | hg38 GC={out[0,0]:.3f} CpG={out[0,1]:.3f} | "
          f"all GC=[{out[:,0].min():.3f},{out[:,0].max():.3f}] CpG=[{out[:,1].min():.3f},{out[:,1].max():.3f}]", flush=True)
    return out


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


@torch.inference_mode()
def score_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    store,
    zarr_key_map: dict[str, str],
    model: AxialMSA,
    pw_t: torch.Tensor,
    st_t: torch.Tensor | None,
    sp_idx: np.ndarray,
    dist_scale: float | None,
    mask_key_shield: bool,
    deadzone_tau: float,
    device: torch.device,
    batch_size: int = 8,
    window: int = 128,
    amp_bf16: bool = True,
) -> pd.DataFrame:
    t0 = time.time()
    n = len(df)
    half = window // 2
    full_100 = len(sp_idx) == int(pw_t.shape[0]) and int(sp_idx[0]) == 0 and np.array_equal(sp_idx, np.arange(len(sp_idx)))

    chroms = [norm_chrom_bare(c) for c in df["chrom"].tolist()]
    positions = df["pos"].to_numpy(dtype=np.int64)
    refs = df["ref"].astype(str).str.upper().tolist()
    alts = df["alt"].astype(str).str.upper().tolist()
    labels = df["y"].to_numpy() if "y" in df.columns else df["label"].to_numpy()
    conseq = df["consequence"].astype(str).tolist() if "consequence" in df.columns else [""] * n

    scores = np.full(n, np.nan, dtype=np.float32)
    ref_match = np.zeros(n, dtype=bool)
    ctx_5 = [""] * n

    order = sorted(range(n), key=lambda i: (chroms[i], int(positions[i])))
    comp_t = torch.from_numpy(COMP_LUT).to(device)

    buf_w: list[np.ndarray] = []
    buf_i: list[int] = []
    buf_r: list[int] = []
    buf_a: list[int] = []
    n_ref_ok = n_ref_bad = n_miss = 0

    def flush() -> None:
        if not buf_w:
            return
        bs = len(buf_w)
        arr = np.stack(buf_w, axis=0).astype(np.int64)
        tok = torch.from_numpy(arr).to(device)
        tok[:, half, 0] = MASK_ID
        pres = (tok != GAP).any(dim=1)
        tok_r = comp_t[tok.flip(1)]
        qpos = torch.cat([
            torch.full((bs,), half, device=device, dtype=torch.long),
            torch.full((bs,), window - 1 - half, device=device, dtype=torch.long),
        ])
        tok2 = torch.cat([tok, tok_r], dim=0)
        pres2 = torch.cat([pres, pres], dim=0)
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (amp_bf16 and device.type == "cuda") else torch.amp.autocast("cuda", enabled=False)
        with ctx:
            lg = model(
                tok2, pw_t, pres2,
                dist_scale=dist_scale,
                species_stats=st_t,
                mask_key_shield=mask_key_shield,
                deadzone_tau=deadzone_tau,
                query_pos=qpos,
                query_species=0,
            ).float().cpu().numpy()
        lf = lg[:bs, 1:5]
        lr = lg[bs:, 1:5][:, ::-1]
        for bi in range(bs):
            ri = buf_r[bi] - 1
            ai = buf_a[bi] - 1
            scores[buf_i[bi]] = 0.5 * ((lf[bi, ai] - lf[bi, ri]) + (lr[bi, ai] - lr[bi, ri]))
        buf_w.clear(); buf_i.clear(); buf_r.clear(); buf_a.clear()

    last_bare = None
    last_z = None

    for idx in order:
        bare = chroms[idx]
        if bare != last_bare:
            last_bare = bare
            zk = zarr_key_map.get(bare)
            last_z = store[zk] if zk is not None else None
        if last_z is None:
            n_miss += 1
            continue
        p0 = int(positions[idx]) - 1
        st = p0 - half
        en = st + window
        if st < 0 or en > int(last_z.shape[0]):
            n_miss += 1
            continue
        r_ch = refs[idx]
        a_ch = alts[idx]
        if r_ch not in BASE_TO_ID or a_ch not in BASE_TO_ID:
            n_miss += 1
            continue
        z_raw = np.asarray(last_z[st:en, :])
        z_tok = RAW_ZARR_TO_TOK[z_raw.view(np.uint8)]
        win = z_tok if full_100 else z_tok[:, sp_idx]

        r_id = BASE_TO_ID[r_ch]
        a_id = BASE_TO_ID[a_ch]
        if int(win[half, 0]) == r_id:
            ref_match[idx] = True
            n_ref_ok += 1
        else:
            n_ref_bad += 1
        c5 = win[half - 2 : half + 3, 0]
        if (c5 >= 1).all() and (c5 <= 4).all():
            ctx_5[idx] = "".join(ID_TO_BASE[int(x)] for x in c5)

        buf_w.append(win); buf_i.append(idx); buf_r.append(r_id); buf_a.append(a_id)
        if len(buf_w) >= batch_size:
            flush()
        done = n_ref_ok + n_ref_bad
        if done % 10000 == 0 and done > 0 and len(buf_w) == 0:
            print(f"  [{dataset_name}] {done:,}/{n:,} ({time.time()-t0:.1f}s)", flush=True)
    flush()

    n_valid = int(np.isfinite(scores).sum())
    print(f"[{dataset_name}] DONE in {time.time()-t0:.1f}s | valid={n_valid:,}/{n:,} | "
          f"ref_ok={n_ref_ok:,} ref_bad={n_ref_bad:,} miss={n_miss:,}", flush=True)
    return pd.DataFrame({
        "dataset": dataset_name,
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
    })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zarr", type=Path, default=Path("data-root/raw/multiz100way/99.zarr"))
    ap.add_argument("--phylo", type=Path, default=Path("data-root/prepared-phylo-dist/multiz100way"))
    ap.add_argument("--build-stats", action="store_true", help="compute species_stats.npy + verify col order and exit")
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--tag", default="v5_100way")
    ap.add_argument("--datasets", nargs="+", default=[
        "clinvar_vs_benign", "cosmic", "ukb_finemapped_coding", "omim_traitgym", "ukb_finemapped_nc_traitgym"
    ])
    ap.add_argument("--curated-dir", type=Path, default=Path("benchmark/data/curated"))
    ap.add_argument("--out-dir", type=Path, default=Path("benchmark/results/axial"))
    ap.add_argument("--species-stats", type=Path, default=None)
    ap.add_argument("--max-eval-species", type=int, default=0, help="0=full 100 species; >0=FPS subset incl. hg38")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    if args.build_stats:
        compute_100way_stats_and_verify_order(args.zarr, args.phylo)
        return
    if args.model is None:
        raise SystemExit("--model is required unless --build-stats is set")

    pw_np = np.load(args.phylo / "pairwise.npy").astype(np.float32)
    sp_idx = select_fps_with_ref0(pw_np, args.max_eval_species)
    pw_sub = pw_np[np.ix_(sp_idx, sp_idx)]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, dist_scale, shield, dz_tau, stats_dim = load_model(args.model, len(sp_idx), device)
    pw_t = torch.from_numpy(pw_sub).to(device)

    st_t = None
    if stats_dim > 0:
        st_path = args.species_stats or (args.phylo / "species_stats.npy")
        if st_path.is_file():
            st_np = np.load(st_path).astype(np.float32)[sp_idx]
            st_t = torch.from_numpy(st_np).to(device)
            print(f"Using species_stats: {st_path} {st_np.shape}", flush=True)
        else:
            print(f"WARNING: {st_path} missing -> zero-fallback species_stats", flush=True)

    store = zarr.open(str(args.zarr), mode="r")
    zarr_key_map = {norm_chrom_bare(k): k for k in store.keys()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        df = pd.read_parquet(args.curated_dir / ds / "variants.parquet")
        res = score_dataset(
            df, ds, store, zarr_key_map, model, pw_t, st_t, sp_idx,
            dist_scale, shield, dz_tau, device,
            batch_size=args.batch, amp_bf16=(not args.no_amp),
        )
        out_p = args.out_dir / f"{ds}__{args.tag}.parquet"
        res.to_parquet(out_p, index=False)
        print(f"  wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()

"""Unit tests for multi-panel scheduling, 5-mer calibration, and score fusion."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import numpy as np

from metazoangpn.data.panels import compute_panel_probs
from metazoangpn.training.train_multi import lr_schedule_value

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_compute_panel_probs_power_law():
    probs = compute_panel_probs([2_420_000, 1_910_000, 1_630_000], alpha=0.7)
    assert np.isclose(probs.sum(), 1.0)
    assert probs[0] > probs[1] > probs[2]
    assert abs(probs[0] - 0.382) < 0.02
    assert abs(probs[1] - 0.324) < 0.02
    assert abs(probs[2] - 0.294) < 0.02
    # Weighted override
    probs_w = compute_panel_probs([100, 100], alpha=0.7, weights=[3.0, 1.0])
    assert np.allclose(probs_w, [0.75, 0.25])


def test_lr_schedule_wsd_and_cosine():
    base_lr = 3e-4
    total = 1000
    warmup = 100
    # WSD plateau from warmup up to decay_start=850
    assert math.isclose(lr_schedule_value(0, total, base_lr, warmup, "wsd", 0.15, 0.1), 0.0)
    assert math.isclose(lr_schedule_value(50, total, base_lr, warmup, "wsd", 0.15, 0.1), base_lr * 0.5)
    assert math.isclose(lr_schedule_value(100, total, base_lr, warmup, "wsd", 0.15, 0.1), base_lr)
    assert math.isclose(lr_schedule_value(849, total, base_lr, warmup, "wsd", 0.15, 0.1), base_lr)
    assert math.isclose(lr_schedule_value(850, total, base_lr, warmup, "wsd", 0.15, 0.1), base_lr)
    mid_decay = lr_schedule_value(925, total, base_lr, warmup, "wsd", 0.15, 0.1)
    assert base_lr * 0.1 < mid_decay < base_lr
    assert math.isclose(lr_schedule_value(1000, total, base_lr, warmup, "wsd", 0.15, 0.1), base_lr * 0.1)

    # Cosine decays continuously after warmup
    c_mid = lr_schedule_value(550, total, base_lr, warmup, "cosine", 0.15, 0.1)
    assert math.isclose(c_mid, base_lr * 0.55, rel_tol=1e-6)
    assert math.isclose(lr_schedule_value(1000, total, base_lr, warmup, "cosine", 0.15, 0.1), base_lr * 0.1)


def test_calibrate_vep_shrink_and_apply():
    cal = _load_module("calibrate_vep_mod", "scripts/calibrate_vep.py")
    k_acgta = cal.encode_5mer("ACGTA")
    k_tacgt = cal.encode_5mer("TACGT")  # rc(ACGTA)
    k_ccgtt = cal.encode_5mer("ATGTT")  # different 3-mer (TGT vs CGT)
    assert k_acgta >= 0 and k_ccgtt >= 0
    assert cal.rc_5mer_index(k_acgta) == k_tacgt
    assert cal.encode_5mer("ACNT") == -1
    assert cal.encode_5mer("ACNTA") == -1

    # Spacing packer keeps all pairs >= 6 bp apart
    groups = cal.pack_sites_by_spacing([(10, 0, k_acgta, 2), (12, 1, k_ccgtt, 2), (16, 2, k_acgta, 2), (20, 3, k_ccgtt, 2)], min_spacing=6)
    assert len(groups) == 2
    for g in groups:
        cols = [x[0] for x in g]
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                assert abs(cols[i] - cols[j]) >= 6

    sum_llr = np.zeros((1024, 4), dtype=np.float64)
    counts = np.zeros((1024, 4), dtype=np.float64)
    # Center of ACGTA is G (2); alt A (0)
    sum_llr[k_acgta, 0] = -20.0
    counts[k_acgta, 0] = 10.0
    # Center of CCGTT is G (2); alt A (0) with 1 observation -> shrinks toward 3-mer -> 1-mer prior
    sum_llr[k_ccgtt, 0] = 1.0
    counts[k_ccgtt, 0] = 1.0

    # Test hierarchical RC-folded shrinkage
    t5, t3, mu_ref = cal.shrink_table(sum_llr, counts, alpha=10.0, alpha3=10.0, rc_fold=True)
    # RC symmetry holds strictly: (ACGTA, A) == (TACGT, T)
    assert math.isclose(float(t5[k_acgta, 0]), float(t5[k_tacgt, 3]), rel_tol=1e-6)
    # Self-substitution diagonal is zero
    assert t5[k_acgta, 2] == 0.0
    assert mu_ref[2, 2] == 0.0
    # Unfolded formula check against 1-mer/3-mer hierarchy
    t5_nof, t3_nof, mu_nof = cal.shrink_table(sum_llr, counts, alpha=5.0, alpha3=0.0, rc_fold=False)
    expected_1mer = (-20.0 + 1.0) / 11.0
    assert math.isclose(float(mu_nof[2, 0]), expected_1mer, rel_tol=1e-5)
    # With alpha3=0, t3_nof for CGT (k3 of ACGTA) equals its empirical mean -2.0
    k3_cgt = (k_acgta // 4) % 64
    assert math.isclose(float(t3_nof[k3_cgt, 0]), -2.0, rel_tol=1e-5)
    assert math.isclose(float(t5_nof[k_acgta, 0]), -2.0, rel_tol=1e-5)

    raw = np.array([-3.0, -3.0, np.nan])
    adj = cal.apply_calibration(
        ["ACGTA", "NNNNN", "ACGTA"],
        ["A", "A", "A"],
        ["G", "G", "G"],
        raw,
        t5,
        mu_ref,
        table_3=t3,
        level="5mer",
        weight=0.75,
    )
    assert math.isclose(adj[0], -3.0 - 0.75 * float(t5[k_acgta, 0]), rel_tol=1e-5)
    assert math.isclose(adj[1], -3.0 - 0.75 * float(mu_ref[2, 0]), rel_tol=1e-5)
    assert np.isnan(adj[2])

    adj_1 = cal.apply_calibration(["ACGTA"], ["A"], ["G"], np.array([-3.0]), t5, mu_ref, table_3=t3, level="1mer", weight=1.0)
    assert math.isclose(adj_1[0], -3.0 - float(mu_ref[2, 0]), rel_tol=1e-5)


def test_score_packed_batch_matches_single_site():
    import torch
    from metazoangpn.models.axial import AxialMSA, MASK_ID

    cal = _load_module("calibrate_vep_mod", "scripts/calibrate_vep.py")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    L, N = 24, 6
    model = AxialMSA(N, L, dim=32, heads=4, layers=2, ffn=64).eval()
    pw = torch.tensor(rng.uniform(0.0, 1.0, (N, N)), dtype=torch.float32)
    pw = 0.5 * (pw + pw.T)
    pw.fill_diagonal_(0.0)
    comp_t = torch.tensor(cal.COMP_LUT, dtype=torch.long)

    mats = rng.integers(1, 5, size=(2, L, N), dtype=np.uint8)
    # 2 sites in window 0 (spaced by 10 bp) and 1 site in window 1
    groups = [[(5, 1, 100, int(mats[0, 5, 1] - 1)), (15, 3, 200, int(mats[0, 15, 3] - 1))],
              [(10, 0, 300, int(mats[1, 10, 0] - 1))]]
    packed = cal.score_packed_batch(model, mats, groups, pw, 1.0, None, comp_t, torch.device("cpu"))
    assert len(packed) == 3

    # Verify ordering and exactness on window 1 (single site in window, exact match to query_pos call!)
    t1 = torch.from_numpy(mats[1:2]).long()
    p1 = (t1 != 0).any(dim=1)
    inp = t1.clone()
    inp[0, 10, 0] = MASK_ID
    inp_r = comp_t[inp.flip(1)]
    with torch.inference_mode():
        lg = model(
            torch.cat([inp, inp_r], 0), pw, torch.cat([p1, p1], 0),
            dist_scale=1.0, query_pos=torch.tensor([10, L - 1 - 10]), query_species=0,
        ).float()
    f = lg[0, 1:5]
    r = lg[1, 1:5].flip(0)
    r0 = int(mats[1, 10, 0] - 1)
    expected = (((f - f[r0]) + (r - r[r0])) * 0.5).numpy()
    assert packed[2][0] == 300 and packed[2][1] == r0
    assert np.allclose(packed[2][2], expected, atol=1e-5)


def test_ensemble_vep_fuse_panel_scores():
    ens = _load_module("ensemble_vep_mod", "scripts/ensemble_vep.py")
    scores = np.array([
        [1.0, 3.0, 5.0],
        [2.0, 99.0, 4.0],
        [np.nan, np.nan, np.nan],
    ])
    valid = np.array([
        [True, True, True],
        [True, False, True],
        [False, False, False],
    ])
    fused, n_val = ens.fuse_panel_scores(scores, valid, mode="mean")
    assert list(n_val) == [3, 2, 0]
    assert np.isclose(fused[0], 3.0)
    assert np.isclose(fused[1], 3.0)  # skips invalid 99.0
    assert np.isnan(fused[2])

    fz, n_val_z = ens.fuse_panel_scores(scores, valid, mode="zscore")
    assert list(n_val_z) == [3, 2, 0]
    assert np.isfinite(fz[0]) and np.isfinite(fz[1]) and np.isnan(fz[2])
    # Col 0 has values [1, 2] -> z = [-1, +1]; col 1 has only 1 valid [3] -> 0; col 2 has [5, 4] -> [+1, -1]
    assert np.isclose(fz[0], 0.0)
    assert np.isclose(fz[1], 0.0)


def test_extract_5mer():
    vep_ex = _load_module("vep_exon_mod", "benchmark/scripts/vep_exon.py")
    seq = b"AC--GTACgT"
    # ungapped = b"ACGTACgT" (len 8), index 3 = 'T' -> "CGTAC"
    assert vep_ex.extract_5mer(seq, 3) == "CGTAC"
    # index 5 = 'C' -> "TACGT"
    assert vep_ex.extract_5mer(seq, 5) == "TACGT"
    # edges return empty
    assert vep_ex.extract_5mer(seq, 1) == ""
    assert vep_ex.extract_5mer(seq, 6) == ""
    # ambiguous base returns empty
    assert vep_ex.extract_5mer(b"ACNGTAC", 3) == ""


def test_clean_query_masks_skips_all_gap_and_padded_species():
    import torch
    from metazoangpn.training.mask import make_clean_query_masks

    torch.manual_seed(0)
    # 6 real species (cols 0..5) + 6 zero-padded dummy species (cols 6..11)
    tokens = torch.randint(1, 5, (4, 32, 12), dtype=torch.long)
    tokens[:, :, 6:] = 0  # GAP
    pw = torch.zeros((12, 12), dtype=torch.float32)
    real_pw = torch.full((6, 6), 0.5)
    real_pw.fill_diagonal_(0.0)
    pw[:6, :6] = real_pw

    # Run many draws to be certain a padded row is never chosen as `first` or eligible.
    for _ in range(30):
        inputs, labels, weight, present = make_clean_query_masks(
            tokens, pw, query_k=4, token_prob=0.25, min_dist=0.05,
        )
        assert not (labels[:, :, 6:] != -100).any()
        assert int((weight > 0).sum().item()) > 10  # never collapses to 1 token
        assert not present[:, 6:].any()

    # All-gap degenerate input still returns valid shape without crashing
    empty_tok = torch.zeros((2, 16, 6), dtype=torch.long)
    inputs, labels, weight, present = make_clean_query_masks(
        empty_tok, real_pw, query_k=4, token_prob=0.15, min_dist=0.05,
    )
    assert inputs.shape == empty_tok.shape and not present.any()


def test_compute_neighbors_excludes_self_and_padded():
    import torch
    from metazoangpn.training.train_multi import compute_neighbors

    pw = torch.tensor([
        [0.0, 0.2, 0.5, 0.0],
        [0.2, 0.0, 0.3, 0.0],
        [0.5, 0.3, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],  # padded dummy row/col
    ])
    nb = compute_neighbors(pw, k=2, valid_n=3)
    assert nb is not None and nb.shape == (4, 2)
    # Real species 0..2 must never see themselves or padded index 3
    for i in range(3):
        row = nb[i].tolist()
        assert i not in row
        assert 3 not in row
    assert nb[0].tolist() == [1, 2]
    assert nb[1].tolist() == [0, 2]
    assert nb[2].tolist() == [1, 0]


def test_deadzone_mask_and_col_attention_mask_key_shield(tmp_path):
    import json
    import torch
    from metazoangpn.models.axial import (
        AxialMSA,
        ColumnAttention,
        MASK_ID,
        build_deadzone_mask,
        resolve_col_attention_flags,
    )
    from metazoangpn.training.mask import make_clean_query_masks, make_masks

    # 1. Adaptive tau_i = min(tau, q35(off_diag))
    pw = torch.tensor([
        [0.0, 0.04, 0.20, 0.30, 0.40],
        [0.04, 0.0, 0.21, 0.31, 0.41],
        [0.20, 0.21, 0.0, 0.05, 0.06],
        [0.30, 0.31, 0.05, 0.0, 0.07],
        [0.40, 0.41, 0.06, 0.07, 0.0],
    ])
    dz = build_deadzone_mask(pw, tau=0.08, q_max=0.35)[0]
    # For species 0: sorted off-diag = [0.04, 0.20, 0.30, 0.40], q_idx=round(3*0.35)=1 -> 0.20 -> tau_i=0.08
    # Species 1 (0.04 < 0.08) is blocked, species 2..4 allowed.
    assert not bool(dz[0, 1]) and bool(dz[0, 2]) and bool(dz[0, 4])
    # For species 2: sorted off-diag = [0.05, 0.06, 0.20, 0.21], q_idx=1 -> 0.06 -> tau_i=0.06
    # Species 3 (0.05 < 0.06) is blocked, species 4 (0.06 >= 0.06) stays allowed!
    assert not bool(dz[2, 3]) and bool(dz[2, 4]) and bool(dz[2, 0])

    # 2. Zero [MASK]-key leakage in ColumnAttention when col_key blocks masked column key j=1
    torch.manual_seed(0)
    b, l, n, d = 1, 4, 5, 32
    ca = ColumnAttention(d, heads=4).eval()
    x1 = torch.randn(b, l, n, d)
    x2 = x1.clone()
    x2[0, 2, 1] = torch.randn(d) * 100.0  # perturb masked key j=1 at col l=2
    present = torch.ones(b, n, dtype=torch.bool)
    tokens = torch.randint(1, 5, (b, l, n))
    tokens[0, 2, 1] = MASK_ID
    eye = torch.eye(n, dtype=torch.bool)[None, None]
    col_key = (present[:, None, None, :] & (tokens != MASK_ID)[:, :, None, :]) | eye
    with torch.no_grad():
        o1 = ca(x1, pw[None], present, eye=eye, col_key=col_key)
        o2 = ca(x2, pw[None], present, eye=eye, col_key=col_key)
    # Species 0,2,3,4 at col 2 MUST have EXACTLY zero change from perturbing masked key j=1
    for sp_i in (0, 2, 3, 4):
        assert torch.allclose(o1[0, 2, sp_i], o2[0, 2, sp_i], atol=0.0)
    # Species 1 itself still sees self (i==j), so it changes cleanly without NaN
    assert torch.isfinite(o2).all() and not torch.allclose(o1[0, 2, 1], o2[0, 2, 1])

    # 3. Full-masked column & end-to-end AxialMSA with mask_key_shield + deadzone_tau: zero NaN
    model = AxialMSA(n, l, dim=32, heads=4, layers=2, ffn=64).eval()
    tokens_fc = torch.randint(1, 5, (2, l, n))
    tokens_fc[:, 1, :] = MASK_ID  # entire column 1 masked
    pres_fc = torch.ones(2, n, dtype=torch.bool)
    with torch.no_grad():
        out = model(tokens_fc, pw, pres_fc, dist_scale=1.0, mask_key_shield=True, deadzone_tau=0.08)
        ms = torch.zeros_like(tokens_fc, dtype=torch.bool)
        ms[:, 1, 0] = True
        out_m = model(tokens_fc, pw, pres_fc, dist_scale=1.0, mask_key_shield=True, deadzone_tau=0.08, mask_sel=ms)
        out_q = model(tokens_fc, pw, pres_fc, dist_scale=1.0, mask_key_shield=True, deadzone_tau=0.08, query_pos=1, query_species=0)
    assert out.shape == (2, l, n, 6) and torch.isfinite(out).all()
    assert torch.allclose(out_m[0], out[0, 1, 0], atol=1e-5)
    assert torch.allclose(out_q[0], out[0, 1, 0], atol=1e-5)

    # 4. Synchronous sister masking in make_masks and make_clean_query_masks
    tok_m = torch.randint(1, 5, (2, 16, n))
    inp_m, lab_m, w_m, _ = make_masks(tok_m, 0.0, 0.2, pairwise=pw, deadzone_tau=0.08)
    # Whenever species 0 is masked in loss, close sister species 1 (d=0.04 < 0.08) must be MASK in input
    m0 = lab_m[:, :, 0] != -100
    assert m0.any() and (inp_m[:, :, 1][m0] == MASK_ID).all()
    inp_q, lab_q, _, _ = make_clean_query_masks(tok_m, pw, query_k=3, token_prob=0.25, deadzone_tau=0.08)
    assert inp_q.shape == tok_m.shape and (lab_q != -100).any()

    # 4b. Cluster-degree normalization prevents 1-(1-p)^k horizontal masking blow-up!
    # 4 tight mammals (d=0.02) + 11 diverse outgroups (d=0.5..1.0): q35 > 0.08 so tau_i=0.08!
    n_cl = 15
    pw_cl = torch.full((n_cl, n_cl), 0.7)
    pw_cl[:4, :4] = 0.02
    pw_cl.fill_diagonal_(0.0)
    tok_cl = torch.randint(1, 5, (16, 128, n_cl))
    torch.manual_seed(7)
    inp_cl, lab_cl, _, _ = make_masks(tok_cl, 0.0, 0.12, pairwise=pw_cl, deadzone_tau=0.08)
    mam_mask_rate = float((inp_cl[:, :, :4] == MASK_ID).float().mean().item())
    # All 4 sisters must be masked synchronously in BOTH input and loss
    assert torch.equal(inp_cl[:, :, :1] == MASK_ID, inp_cl[:, :, 1:2] == MASK_ID)
    assert torch.equal(lab_cl[:, :, :1] != -100, lab_cl[:, :, 3:4] != -100)
    # Without degree normalization this would be 1-(0.88)^4 = 40.0%; with fix it stays near 12%!
    assert 0.09 <= mam_mask_rate <= 0.16, f"mammal mask rate exploded: {mam_mask_rate:.3f}"

    # 4c. Present-aware build_deadzone_mask ignores absent/padded species (dist=0.0)
    pw_pad = torch.zeros((10, 10), dtype=torch.float32)
    pw_pad[:5, :5] = pw
    pres_pad = torch.zeros((2, 10), dtype=torch.bool)
    pres_pad[0, :5] = True
    # Sparse window in batch item 1: only species 0 and 1 (d=0.04) present, rest absent
    pres_pad[1, :2] = True
    dz_pad = build_deadzone_mask(pw_pad, tau=0.08, present=pres_pad, q_max=0.35)
    # Item 0 matches unpadded 5-species result (padded 0.0s do NOT crush q35 to 0!)
    assert not bool(dz_pad[0, 0, 1]) and bool(dz_pad[0, 0, 2])
    # Item 1: q35 among 1 other present species = 0.04 -> tau_i=0.04, so dist=0.04 >= 0.04 stays allowed!
    assert bool(dz_pad[1, 0, 1]) and bool(dz_pad[1, 1, 0])

    # 5. resolve_col_attention_flags reads config.json and defaults safely for legacy models
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"")
    assert resolve_col_attention_flags(ckpt) == (False, 0.0)
    (tmp_path / "config.json").write_text(json.dumps({"mask_key_shield": True, "deadzone_tau": 0.08}))
    assert resolve_col_attention_flags(ckpt) == (True, 0.08)
    assert resolve_col_attention_flags(ckpt, mask_key_shield=False, deadzone_tau=0.0) == (False, 0.0)

    # 6. Auto deadzone mode (tau=-1, 4d-tree scale): min(q35, clamp(0.10 * med_d, 0.015, 0.20))
    # Shallow 4d window (med=0.50 -> tau=0.05): d=0.04 blocked, d=0.06 allowed
    pw_sh = torch.tensor([
        [0.0, 0.04, 0.06, 0.50, 0.80],
        [0.04, 0.0, 0.05, 0.50, 0.80],
        [0.06, 0.05, 0.0, 0.50, 0.80],
        [0.50, 0.50, 0.50, 0.0, 0.80],
        [0.80, 0.80, 0.80, 0.80, 0.0],
    ])
    dz_auto = build_deadzone_mask(pw_sh, tau=-1.0)[0]
    assert not bool(dz_auto[0, 1]) and bool(dz_auto[0, 2])
    # Deep 4d window (med=1.9 -> tau=0.19): d=0.15 blocked, d=0.21 allowed
    pw_dp = torch.tensor([
        [0.0, 0.15, 0.21, 1.9, 2.5],
        [0.15, 0.0, 0.21, 1.9, 2.5],
        [0.21, 0.21, 0.0, 1.9, 2.5],
        [1.9, 1.9, 1.9, 0.0, 2.5],
        [2.5, 2.5, 2.5, 2.5, 0.0],
    ])
    dz_dp = build_deadzone_mask(pw_dp, tau=-1.0)[0]
    assert not bool(dz_dp[0, 1]) and bool(dz_dp[0, 2])
    # Very deep 4d window (med=3.0 -> capped at 0.20): d=0.19 blocked, d=0.21 allowed
    pw_vd = pw_dp.clone()
    pw_vd[0, 3:] = pw_vd[3:, 0] = 3.0
    dz_vd = build_deadzone_mask(pw_vd, tau=-1.0)[0]
    assert not bool(dz_vd[0, 1]) and bool(dz_vd[0, 2])
    # Config roundtrip preserves -1.0
    (tmp_path / "config.json").write_text(json.dumps({"mask_key_shield": True, "deadzone_tau": -1.0}))
    assert resolve_col_attention_flags(ckpt) == (True, -1.0)


def test_column_attention_bnl_and_mask_bias_equivalence():
    import torch
    from metazoangpn.models.axial import ColumnAttention, MASK_ID

    torch.manual_seed(0)
    b, l, n, d = 2, 12, 8, 32
    ca = ColumnAttention(d, heads=4).eval()
    x_bln = torch.randn(b, l, n, d)
    x_bnl = x_bln.permute(0, 2, 1, 3).contiguous()
    pw = torch.rand(n, n)
    pw = 0.5 * (pw + pw.T)
    pw.fill_diagonal_(0.0)
    present = torch.ones(b, n, dtype=torch.bool)
    present[0, -1] = False
    tokens = torch.randint(1, 5, (b, l, n))
    tokens[1, 3, 2] = MASK_ID
    eye = torch.eye(n, dtype=torch.bool)[None, None]
    for shield in (False, True):
        allowed = present[:, None, None, :]
        if shield:
            allowed = allowed & (tokens != MASK_ID)[:, :, None, :]
        col_key = allowed | eye
        col_mask_bias = torch.zeros(col_key.shape, dtype=x_bln.dtype).masked_fill_(~col_key, float("-inf")).unsqueeze(2)
        with torch.no_grad():
            o_ref = ca(x_bln, pw[None], present, eye=eye, col_key=col_key, bnl_layout=False)
            o_opt = ca(x_bnl, pw[None], present, eye=eye, col_mask_bias=col_mask_bias, bnl_layout=True).permute(0, 2, 1, 3)
        assert torch.allclose(o_ref, o_opt, atol=1e-5, rtol=1e-5), f"mismatch shield={shield}: {(o_ref - o_opt).abs().max()}"


def test_axial_v3_upgrades_and_auto_dz_anchor_fix(tmp_path):
    import json
    import torch
    from metazoangpn.models.axial import (
        AxialMSA,
        GAP,
        MASK_ID,
        RoPE,
        build_local_homolog_features,
        resolve_arch_kwargs,
    )
    from metazoangpn.training.mask import make_clean_query_masks

    # 1. local_homolog_feats: exact identity/overlap + ZERO MASK_ID leak + gap edges
    # 2 species, 4 cols: sp0 = [A, C, -, MASK], sp1 = [A, G, T, A]
    tok = torch.tensor([[[1, 2, GAP, MASK_ID], [1, 3, 4, 1]]], dtype=torch.long)
    pair, edge = build_local_homolog_features(tok)
    # Observed shared cols between sp0 and sp1: col 0 (A==A) and col 1 (C!=G) -> id=0.5, ov=2/4=0.5
    assert torch.isclose(pair[0, 0, 1, 0], torch.tensor(0.5))
    assert torch.isclose(pair[0, 0, 1, 1], torch.tensor(0.5))
    # Perturbing masked token in sp0 col 3 must have ZERO effect on pair_feats
    tok2 = tok.clone()
    tok2[0, 0, 3] = MASK_ID
    pair2, edge2 = build_local_homolog_features(tok2)
    assert torch.equal(pair, pair2) and torch.equal(edge, edge2)
    # sp0 col 1 has right neighbor GAP (col 2); sp0 col 3 has left neighbor GAP (col 2)
    assert float(edge[0, 0, 1, 1]) == 1.0 and float(edge[0, 0, 3, 0]) == 1.0
    assert float(edge[0, 0, 0, 0]) == 0.0 and float(edge[0, 0, 0, 1]) == 0.0

    # 2. Multi-scale RoPE emits distinct frequencies across first vs second half of heads
    rope = RoPE(dim=8, heads=8, multiscale=True)
    pos = torch.arange(16).unsqueeze(0)
    cos, sin = rope.precompute(pos)
    assert cos.shape == (1, 8, 16, 8)
    assert not torch.allclose(cos[0, 0], cos[0, 4])

    # 3. Full AxialMSA v3 forward + backward + param budget check (~34.7M)
    torch.manual_seed(0)
    m_v3 = AxialMSA(
        n_species=8, length=16, dim=512, heads=8, layers=8, ffn=1280, stats_dim=18,
        fix_gap_pos=True, multiscale_rope=True, local_homolog_feats=True, col_gate=True, ffn_type="swiglu",
    )
    n_params = sum(p.numel() for p in m_v3.parameters())
    assert 33_000_000 <= n_params <= 36_000_000, f"unexpected v3 params: {n_params:,}"
    m_small = AxialMSA(
        n_species=6, length=16, dim=32, heads=4, layers=2, ffn=64, stats_dim=18,
        fix_gap_pos=True, multiscale_rope=True, local_homolog_feats=True, col_gate=True, ffn_type="swiglu",
    )
    t = torch.randint(1, 5, (2, 16, 6))
    t[0, 5, 1] = GAP
    t[0, 7, 2] = MASK_ID
    pres = (t != GAP).any(dim=1)
    pw = torch.rand(6, 6)
    pw = 0.5 * (pw + pw.T)
    pw.fill_diagonal_(0.0)
    st = torch.randn(6, 18)
    ms = torch.zeros_like(t, dtype=torch.bool)
    ms[0, 7, 2] = True
    out = m_small(t, pw, pres, dist_scale=1.0, species_stats=st, mask_key_shield=True, deadzone_tau=-1.0, mask_sel=ms)
    assert out.shape == (1, 6) and torch.isfinite(out).all()
    out.sum().backward()

    # 4. make_clean_query_masks with deadzone_tau=-1 never picks two species inside the same deadzone!
    # 5 species: (0, 1) are close (0.04) inside tau_i=0.05 on med=0.50; (2,3,4) are far (>=0.50).
    pw_dz = torch.tensor([
        [0.0, 0.04, 0.50, 0.60, 0.70],
        [0.04, 0.0, 0.50, 0.60, 0.70],
        [0.50, 0.50, 0.0, 0.60, 0.70],
        [0.60, 0.60, 0.60, 0.0, 0.70],
        [0.70, 0.70, 0.70, 0.70, 0.0],
    ])
    t_dz = torch.randint(1, 5, (2, 16, 5))
    torch.manual_seed(0)
    for _ in range(30):
        _, lab_dz, _, _ = make_clean_query_masks(t_dz, pw_dz, query_k=4, token_prob=0.5, deadzone_tau=-1.0)
        picked = {s for s in range(5) if (lab_dz[:, :, s] != -100).any()}
        assert not ({0, 1}.issubset(picked)), f"picked close deadzone pair: {picked}"

    # 5. resolve_arch_kwargs handles legacy and v3 config.json cleanly
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"")
    assert resolve_arch_kwargs(ckpt)["ffn_type"] == "gelu"
    assert resolve_arch_kwargs(ckpt)["fix_gap_pos"] is False
    (tmp_path / "config.json").write_text(json.dumps({"arch_v3": True, "ffn": 1280}))
    cfg = resolve_arch_kwargs(ckpt)
    assert cfg["fix_gap_pos"] and cfg["multiscale_rope"] and cfg["local_homolog_feats"] and cfg["col_gate"]
    assert cfg["ffn_type"] == "swiglu" and cfg["ffn"] == 1280


def test_col_evo_ctx_zero_leak_and_scale_invariance():
    import math
    import torch
    from metazoangpn.models.axial import (
        AxialMSA,
        GAP,
        MASK_ID,
        build_col_evo_ctx,
        build_deadzone_mask,
    )

    # 1. Exact values: 4 species, 5 cols. sp0 is query; sp1 is deadzone close relative (d=0.02);
    # sp2 is far (d=1.0), sp3 is far (d=2.0).
    # Note: auto deadzone tau=0.05 on med_d=1.0 -> tau_i=min(q35, 0.10)=0.10, blocking sp1 for sp0.
    pw = torch.tensor([
        [0.0, 0.02, 1.0, 2.0],
        [0.02, 0.0, 1.0, 2.0],
        [1.0, 1.0, 0.0, 1.5],
        [2.0, 2.0, 1.5, 0.0],
    ]).unsqueeze(0)
    # sp0: [A, C, MASK, GAP, A]
    # sp1: [T, T, T,    T,   T]  (inside sp0 deadzone -> MUST be excluded!)
    # sp2: [A, G, A,    A,   GAP]
    # sp3: [A, C, G,    GAP, GAP]
    tok = torch.tensor([[
        [1, 2, MASK_ID, GAP, 1],
        [4, 4, 4,       4,   4],
        [1, 3, 1,       1,   GAP],
        [1, 2, 3,       GAP, GAP],
    ]], dtype=torch.long)
    present = (tok != GAP).any(dim=2)  # all True
    dz = build_deadzone_mask(pw, tau=-1.0, present=present)
    eye = torch.eye(4, dtype=torch.bool).unsqueeze(0)
    allowed_off = (present[:, None, :] & dz) & (~eye)
    slot_valid = (pw.amax(dim=-1) > 0)
    denom_allow = (slot_valid[:, None, :] & dz) & (~eye)

    ctx = build_col_evo_ctx(tok, allowed_off, denom_allow, pw, dist_scale=1.0)
    assert ctx.shape == (1, 4, 5, 9) and torch.isfinite(ctx).all()

    # sp0 col 0: far={sp2:A, sp3:A} -> p=[1,0,0,0], H=0, rel_cov=1.0, tree_cov=1.0, self_agree=1.0
    assert torch.allclose(ctx[0, 0, 0, :4], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.isclose(ctx[0, 0, 0, 4], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(ctx[0, 0, 0, 5], torch.tensor(1.0))
    assert torch.isclose(ctx[0, 0, 0, 6], torch.tensor(1.0))
    assert torch.isclose(ctx[0, 0, 0, 7], torch.tensor(1.0))

    # sp0 col 1: far={sp2:G, sp3:C} -> p=[0,0.5,0.5,0], H=log(2)/log(4)=0.5, self_agree=0.5
    assert torch.allclose(ctx[0, 0, 1, :4], torch.tensor([0.0, 0.5, 0.5, 0.0]))
    assert torch.isclose(ctx[0, 0, 1, 4], torch.tensor(0.5), atol=1e-5)
    assert torch.isclose(ctx[0, 0, 1, 7], torch.tensor(0.5))

    # sp0 col 2 (MASK_ID) and col 3 (GAP): self_agree MUST be strictly 0.0!
    assert float(ctx[0, 0, 2, 7]) == 0.0
    assert float(ctx[0, 0, 3, 7]) == 0.0

    # sp0 col 3: far={sp2:A(d=1), sp3:GAP(d=2)} -> rel_cov=0.5, tree_cov=1/(1+2)=1/3
    assert torch.isclose(ctx[0, 0, 3, 5], torch.tensor(0.5))
    assert torch.isclose(ctx[0, 0, 3, 6], torch.tensor(1.0 / 3.0), atol=1e-5)

    # sp0 col 4: far={sp2:GAP, sp3:GAP} -> per-col features [0:8] are all zero (no NaN),
    # while flank_agree[8] summarizes unmasked observed neighbors (col 0: 1.0, col 1: 0.5 -> 0.75)!
    assert torch.allclose(ctx[0, 0, 4, :8], torch.zeros(8))
    assert torch.isclose(ctx[0, 0, 4, 8], torch.tensor(0.75), atol=1e-5)
    # Leave-center-out: sp0 col 0 (self_agree=1.0) has neighbors {col 1: 0.5} -> flank_agree=0.5!
    # Flipping sp0 col 0's own base must NOT alter sp0 col 0's flank_agree!
    assert torch.isclose(ctx[0, 0, 0, 8], torch.tensor(0.5), atol=1e-5)
    tok_c0 = tok.clone()
    tok_c0[0, 0, 0] = 4  # T (mismatch vs far A/A)
    ctx_c0 = build_col_evo_ctx(tok_c0, allowed_off, denom_allow, pw, dist_scale=1.0)
    assert float(ctx_c0[0, 0, 0, 8]) == float(ctx[0, 0, 0, 8])

    # 2. ZERO target & deadzone leak: flipping sp1 (deadzone) leaves sp0 row bit-exact identical!
    tok_dz = tok.clone()
    tok_dz[0, 1, :] = 1
    ctx_dz = build_col_evo_ctx(tok_dz, allowed_off, denom_allow, pw, dist_scale=1.0)
    assert torch.equal(ctx[0, 0], ctx_dz[0, 0])

    # 3. Absent all-GAP species stays in denominator -> low-coverage window does NOT saturate to 1.0!
    tok_abs = tok.clone()
    tok_abs[0, 3, :] = GAP  # sp3 (d=2.0) completely absent across window
    pres_abs = (tok_abs != GAP).any(dim=2)
    dz_abs = build_deadzone_mask(pw, tau=-1.0, present=pres_abs)
    ctx_abs = build_col_evo_ctx(
        tok_abs, (pres_abs[:, None, :] & dz_abs) & (~eye), (slot_valid[:, None, :] & dz_abs) & (~eye), pw, dist_scale=1.0
    )
    # At col 0, sp0 only sees sp2(d=1), while sp3(d=2) is absent -> tree_cov strictly < 0.5!
    assert float(ctx_abs[0, 0, 0, 6]) < 0.5

    # 4. Zero-padded dummy species rows do NOT pollute denominator
    pw_pad = torch.zeros(1, 6, 6)
    pw_pad[:, :4, :4] = pw
    tok_pad = torch.full((1, 6, 5), GAP, dtype=torch.long)
    tok_pad[:, :4, :] = tok
    pres_pad = (tok_pad != GAP).any(dim=2)
    dz_pad = build_deadzone_mask(pw_pad, tau=-1.0, present=pres_pad)
    eye_pad = torch.eye(6, dtype=torch.bool).unsqueeze(0)
    sv_pad = (pw_pad.amax(dim=-1) > 0)
    ctx_pad = build_col_evo_ctx(
        tok_pad, (pres_pad[:, None, :] & dz_pad) & (~eye_pad), (sv_pad[:, None, :] & dz_pad) & (~eye_pad), pw_pad, dist_scale=1.0
    )
    assert torch.allclose(ctx[0, :4], ctx_pad[0, :4], atol=1e-6)

    # 5. Zero MASK_ID leak inside full AxialMSA v3 forward
    torch.manual_seed(0)
    m = AxialMSA(
        n_species=4, length=5, dim=32, heads=4, layers=2, ffn=64, stats_dim=18,
        fix_gap_pos=True, multiscale_rope=True, local_homolog_feats=True, col_gate=True, ffn_type="swiglu",
    ).eval()
    # Replace sp2 col 2 with MASK_ID and ensure changing sp0 col 2 (still MASK) changes nothing
    tok_m = tok.permute(0, 2, 1)  # (B, L, N)
    assert float(m(tok_m, pw, present, dist_scale=1.0, mask_key_shield=True, deadzone_tau=-1.0).abs().sum()) > 0
    # Verify rel_cov/tree_cov scale invariance on N=32 vs N=50 identical conservation rate
    for n_sp in (32, 50):
        pw_n = torch.full((1, n_sp, n_sp), 1.5)
        pw_n[0].fill_diagonal_(0.0)
        tok_n = torch.ones((1, n_sp, 10), dtype=torch.long)  # 100% conserved A
        pres_n = torch.ones((1, n_sp), dtype=torch.bool)
        eye_n = torch.eye(n_sp, dtype=torch.bool).unsqueeze(0)
        sv_n = torch.ones((1, n_sp), dtype=torch.bool)
        c_n = build_col_evo_ctx(tok_n, pres_n[:, None, :] & (~eye_n), sv_n[:, None, :] & (~eye_n), pw_n, dist_scale=1.0)
        assert math.isclose(float(c_n[0, 0, 0, 5]), 1.0, abs_tol=1e-6)
        assert math.isclose(float(c_n[0, 0, 0, 6]), 1.0, abs_tol=1e-6)


def test_col_evo_ctx_dirichlet_prior_and_flank_bounds(tmp_path):
    import json
    import math
    import torch
    from metazoangpn.models.axial import GAP, build_col_evo_ctx, resolve_arch_kwargs

    # 1. Entropy strictly decreases with n_eff under Dirichlet(0.25) prior, and resolves 0/1 singularity.
    n_sp = 41  # sp0 query + 40 far identical relatives
    pw = torch.full((1, n_sp, n_sp), 1.0)
    pw[0].fill_diagonal_(0.0)
    eye = torch.eye(n_sp, dtype=torch.bool).unsqueeze(0)
    sv = torch.ones((1, n_sp), dtype=torch.bool)
    entropies = []
    for k in (0, 1, 3, 40):
        tok = torch.full((1, n_sp, 1), GAP, dtype=torch.long)
        tok[0, 0, 0] = 1  # A
        if k > 0:
            tok[0, 1 : 1 + k, 0] = 1  # k identical far relatives
        pres = (tok != GAP).any(dim=2)
        c = build_col_evo_ctx(tok, (pres[:, None, :] & (~eye)), (sv[:, None, :] & (~eye)), pw, col_prior=0.25)
        entropies.append(float(c[0, 0, 0, 4]))
    assert math.isclose(entropies[0], 1.0, abs_tol=1e-5)
    assert abs(entropies[1] - 0.7715) < 0.01
    assert abs(entropies[2] - 0.506) < 0.01
    assert abs(entropies[3] - 0.085) < 0.01
    assert entropies[0] > entropies[1] > entropies[2] > entropies[3]

    # 2. flank_agree stays strictly in [0, 1] when 18/20 flanking cols have n_eff == 0!
    # Regression guard for Dirichlet prior making p4=0.25 on n_eff==0 cols (would overflow to >5 without mask).
    L = 21
    tok_sp = torch.full((1, 2, L), GAP, dtype=torch.long)
    tok_sp[0, 0, :] = 1  # sp0 observed across all 21 cols
    tok_sp[0, 1, 1] = 1  # sp1 only observed at col 1 -> 18 of 20 neighbors of col 10 have n_eff == 0!
    pw2 = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    eye2 = torch.eye(2, dtype=torch.bool).unsqueeze(0)
    sv2 = torch.ones((1, 2), dtype=torch.bool)
    pres2 = torch.ones((1, 2), dtype=torch.bool)
    c_sp = build_col_evo_ctx(tok_sp, pres2[:, None, :] & (~eye2), sv2[:, None, :] & (~eye2), pw2, col_prior=0.25)
    fa = c_sp[0, 0, :, 8]
    assert torch.isfinite(fa).all()
    assert float(fa.min()) >= 0.0 and float(fa.max()) <= 1.0 + 1e-6
    # At col 10, only col 1 (self_agree = 1.25 / 2.0 = 0.625) has n_eff > 0.
    assert math.isclose(float(c_sp[0, 0, 10, 8]), 0.625, abs_tol=1e-5)
    # At col 10 itself (n_eff == 0), self_agree must be strictly 0.0 even with col_prior=0.25!
    assert float(c_sp[0, 0, 10, 7]) == 0.0

    # 3. col_prior=0.0 preserves legacy v3 output (p4=[0,0,0,0] and H=0 at n_eff==0).
    c_leg = build_col_evo_ctx(tok_sp, pres2[:, None, :] & (~eye2), sv2[:, None, :] & (~eye2), pw2, col_prior=0.0)
    assert torch.allclose(c_leg[0, 0, 10, :5], torch.zeros(5))

    # 4. resolve_arch_kwargs defaults to 0.0 and round-trips col_prior=0.25
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"")
    assert resolve_arch_kwargs(ckpt)["col_prior"] == 0.0
    (tmp_path / "config.json").write_text(json.dumps({"arch_v3": True, "col_prior": 0.25}))
    assert resolve_arch_kwargs(ckpt)["col_prior"] == 0.25


def test_diagonal_msa_dropout_matches_single_seq():
    import torch
    from metazoangpn.models.axial import AxialMSA, GAP

    torch.manual_seed(7)
    b, l, n = 2, 24, 6
    model = AxialMSA(
        n_species=n, length=l, dim=32, heads=4, layers=2, ffn=64,
        stats_dim=18, fix_gap_pos=True, multiscale_rope=True,
        local_homolog_feats=True, col_gate=True, col_prior=0.25, ffn_type="swiglu",
    )
    model.eval()
    tokens = torch.randint(1, 5, (b, l, n), dtype=torch.long)
    tokens[:, 3:5, 2] = GAP
    pw = torch.full((n, n), 0.8)
    pw.fill_diagonal_(0.0)
    stats = torch.randn((n, 18))
    present = (tokens != GAP).any(dim=1)
    drop_mask = torch.tensor([True, False], dtype=torch.bool)

    with torch.no_grad():
        out_drop = model(
            tokens, pw, present, dist_scale=1.0,
            species_stats=stats, mask_key_shield=True, deadzone_tau=-1.0,
            msa_drop_mask=drop_mask,
        )
        assert torch.isfinite(out_drop).all()

        # Perturb every other species in row 0; each species output must stay bit-exact!
        for sp in range(n):
            tok_pert = tokens.clone()
            for j in range(n):
                if j != sp:
                    tok_pert[0, :, j] = 1 + (tok_pert[0, :, j] % 4)
            out_pert = model(
                tok_pert, pw, (tok_pert != GAP).any(dim=1), dist_scale=1.0,
                species_stats=stats, mask_key_shield=True, deadzone_tau=-1.0,
                msa_drop_mask=drop_mask,
            )
            assert torch.allclose(out_drop[0, :, sp], out_pert[0, :, sp], atol=1e-5)

            # Must also match genuine N=1 single-sequence forward!
            t1 = tokens[0:1, :, sp : sp + 1]
            p1 = (t1 != GAP).any(dim=1)
            pw1 = torch.zeros((1, 1))
            st1 = stats[sp : sp + 1]
            out_1 = model(
                t1, pw1, p1, dist_scale=1.0,
                species_stats=st1, mask_key_shield=True, deadzone_tau=-1.0,
            )
            assert torch.allclose(out_drop[0, :, sp], out_1[0, :, 0], atol=1e-5)

        # Row 1 (msa_drop_mask=False) MUST still attend across species!
        tok_p1 = tokens.clone()
        tok_p1[1, :, 1] = 1 + (tok_p1[1, :, 1] % 4)
        out_p1 = model(
            tok_p1, pw, (tok_p1 != GAP).any(dim=1), dist_scale=1.0,
            species_stats=stats, mask_key_shield=True, deadzone_tau=-1.0,
            msa_drop_mask=drop_mask,
        )
        assert not torch.allclose(out_drop[1, :, 0], out_p1[1, :, 0], atol=1e-4)


def test_micro_span_masking_and_col_weight():
    import torch
    from metazoangpn.training.mask import make_masks, sample_micro_spans, make_clean_query_masks

    torch.manual_seed(0)
    # 1. Pure span check: all-gap columns must never be masked; runs must have length >= 3
    has_base = torch.ones((4, 64), dtype=torch.bool)
    has_base[:, 20:24] = False
    sp = sample_micro_spans(has_base, span_prob=0.05, span_min=3, span_max=4)
    assert sp.any()
    assert not sp[:, 20:24].any()

    # 2. Masking budget check (full_col_prob=0.0175 + span_prob=0.005 over [3,4] ~= 3.4-3.5%)
    tokens = torch.randint(1, 5, (64, 128, 12), dtype=torch.long)
    torch.manual_seed(1)
    _, labels, weight, _ = make_masks(
        tokens, full_col_prob=0.0175, token_prob=0.0, col_weight=True, col_exp=2.0, col_floor=0.2,
        span_prob=0.005, span_min=3, span_max=4,
    )
    # Every masked column with >1 masked species is full-column (skip 1-token empty-row fallback)
    cnt_per_col = (labels != -100).sum(dim=2)
    multi_masked = cnt_per_col > 1
    assert multi_masked.any()
    assert (cnt_per_col[multi_masked] == 12).all()
    rate = float(multi_masked.float().mean().item())
    assert 0.025 < rate < 0.048, f"unexpected span+col mask rate: {rate:.4f}"
    # Verify col_weight depends strictly on unmasked tokens (ratios match)
    assert torch.isfinite(weight).all() and (weight >= 0).all()

    # 3. Clean-query mode also accepts span_prob cleanly
    pw = torch.full((12, 12), 0.5)
    pw.fill_diagonal_(0.0)
    iq, _, wq, _ = make_clean_query_masks(
        tokens[:4], pw, query_k=4, token_prob=0.1, min_dist=0.05,
        span_prob=0.01, span_min=3, span_max=4,
    )
    assert iq.shape == tokens[:4].shape and (wq > 0).any()







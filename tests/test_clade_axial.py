"""Strict unit & adversarial leakage tests for v6 CladeAxialMSA."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch

from metazoangpn.models.axial import GAP, MASK_ID
from metazoangpn.models.clade_axial import (
    CladeAxialMSA,
    build_clade_structure,
    pack_clade_tensors,
)
from metazoangpn.training.train_clade_axial import make_clade_mlm_batch


def _make_clustered_tree(clade_sizes: list[int], intra: float = 0.05, inter: float = 0.80) -> np.ndarray:
    n = sum(clade_sizes)
    pw = np.full((n, n), inter, dtype=np.float32)
    off = 0
    for sz in clade_sizes:
        pw[off : off + sz, off : off + sz] = intra
        off += sz
    np.fill_diagonal(pw, 0.0)
    return pw


def test_upgma_clade_structure_no_chaining_and_scales():
    # 1. Clean 4-clade clustered tree
    pw = _make_clustered_tree([6, 4, 3, 1], intra=0.06, inter=0.75)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.20)
    assert cs.n_clades == 4
    assert sorted(cs.clade_size.tolist()) == [1.0, 3.0, 4.0, 6.0]
    assert cs.clade_id[0] == 0
    assert (cs.clade_id[:6] == 0).all()
    assert cs.in_clade_dist[-1] == 0.0  # singleton clade
    assert np.isclose(cs.in_clade_dist[0], 0.06, atol=1e-5)

    # 2. Shallow primate-like tree (max=0.14): auto_ratio prevents collapsing all into 1 clade
    rng = np.random.default_rng(7)
    pts = rng.uniform(0.0, 0.14, size=(24, 1))
    pw_shallow = np.abs(pts - pts.T).astype(np.float32)
    cs_sh = build_clade_structure(pw_shallow, clade_thres=0.20, auto_ratio=0.20)
    assert 3 <= cs_sh.n_clades < 24
    assert cs_sh.eff_thres < 0.05

    # 3. Real multiz100way tree if present on disk
    p100 = pathlib.Path("data-root/prepared-phylo-dist/multiz100way/pairwise.npy")
    if p100.is_file():
        pw100 = np.load(p100)
        cs100 = build_clade_structure(pw100, clade_thres=0.20, auto_ratio=0.20)
        c0_sz = int((cs100.clade_id == cs100.clade_id[0]).sum())
        # All 11 primates grouped together, without chaining into placental mammals
        assert 9 <= c0_sz <= 13
        assert 35 <= cs100.n_clades <= 60


@pytest.mark.parametrize("mode", ["masked_pos", "all_pos", "hybrid"])
def test_zero_leak_adversarial_1hop_and_2hop(mode: str):
    """Perturbing ALL members of target's own clade at masked pos must give 0.0 diff."""
    torch.manual_seed(0)
    pw = _make_clustered_tree([5, 4, 3, 2, 2], intra=0.05, inter=0.80)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.20)
    device = torch.device("cpu")
    ct = pack_clade_tensors(cs, device)

    model = CladeAxialMSA(
        dim=64, heads=4, layers=3, ffn=128, d_src=32, src_conv_blocks=2,
        pool_heads=2, stats_dim=8, own_clade_mask_mode=mode,
    ).eval()

    b, l, n = 2, 32, pw.shape[0]
    tokens_a = torch.randint(1, 5, (b, l, n))
    tokens_a[:, 0, -1] = GAP
    tokens_b = tokens_a.clone()

    # Adversarially flip EVERY species in clade 0 (species 0..4) at center pos=16
    pos_m = 16
    tokens_b[:, pos_m, :5] = ((tokens_a[:, pos_m, :5] % 4) + 1)

    # Apply inference masking on clade 0 at pos_m before forward
    src_a = tokens_a.clone()
    src_b = tokens_b.clone()
    src_a[:, pos_m, :5] = MASK_ID
    src_b[:, pos_m, :5] = MASK_ID

    tgt_a = src_a[:, :, 0:1]
    tgt_b = src_b[:, :, 0:1]
    tgt_sp = torch.zeros((b, 1), dtype=torch.long)
    tgt_st = torch.randn(b, 1, 8)
    mpos = (tgt_a == MASK_ID)

    with torch.no_grad():
        la = model(
            tgt_a, src_a, tgt_sp, ct["clade_id"], ct["clade_onehot"],
            ct["in_clade_dist"], ct["clade_dist"],
            target_mask_pos=mpos, target_stats=tgt_st,
        )
        lb = model(
            tgt_b, src_b, tgt_sp, ct["clade_id"], ct["clade_onehot"],
            ct["in_clade_dist"], ct["clade_dist"],
            target_mask_pos=mpos, target_stats=tgt_st,
        )
    assert float((la - lb).abs().max()) == 0.0


def test_flanking_sister_context_active_in_masked_pos_mode():
    """In masked_pos mode, sister bases at UNMASKED flanking positions inform target;
    in all_pos mode, sister clade is blocked everywhere."""
    torch.manual_seed(1)
    pw = _make_clustered_tree([4, 3, 3], intra=0.05, inter=0.80)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.20)
    ct = pack_clade_tensors(cs, torch.device("cpu"))

    b, l, n = 2, 32, pw.shape[0]
    src_a = torch.randint(1, 5, (b, l, n))
    src_a[:, 16, :4] = MASK_ID
    src_b = src_a.clone()
    # Perturb sister species (1..3) ONLY at unmasked flanking position 15 (NOT at masked pos 16)
    src_b[:, 15, 1:4] = ((src_a[:, 15, 1:4] % 4) + 1)

    tgt_ids = src_a[:, :, 0:1]
    tgt_sp = torch.zeros((b, 1), dtype=torch.long)
    mpos = (tgt_ids == MASK_ID)

    m_sel = CladeAxialMSA(dim=64, heads=4, layers=2, ffn=128, d_src=32, pool_heads=2, own_clade_mask_mode="masked_pos").eval()
    m_all = CladeAxialMSA(dim=64, heads=4, layers=2, ffn=128, d_src=32, pool_heads=2, own_clade_mask_mode="all_pos").eval()
    m_all.load_state_dict(m_sel.state_dict())

    with torch.no_grad():
        d_sel = (
            m_sel(tgt_ids, src_a, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], target_mask_pos=mpos)
            - m_sel(tgt_ids, src_b, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], target_mask_pos=mpos)
        )[:, 16, 0].abs().max().item()
        d_all = (
            m_all(tgt_ids, src_a, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], target_mask_pos=mpos)
            - m_all(tgt_ids, src_b, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], target_mask_pos=mpos)
        )[:, 16, 0].abs().max().item()
    assert d_sel > 1e-4, f"Expected flanking sister context signal in masked_pos mode, got {d_sel}"
    assert d_all == 0.0, f"Expected exact zero sister sensitivity in all_pos mode, got {d_all}"


@pytest.mark.parametrize("mode", ["masked_pos", "all_pos", "hybrid"])
def test_msa_drop_matches_single_seq_exact(mode: str):
    """msa_drop_mask=True on N=16 must match true N=1 single-sequence pass within atol=1e-5."""
    torch.manual_seed(2)
    pw16 = _make_clustered_tree([4, 4, 4, 4], intra=0.05, inter=0.80)
    cs16 = build_clade_structure(pw16, clade_thres=0.20, auto_ratio=0.20)
    ct16 = pack_clade_tensors(cs16, torch.device("cpu"))

    pw1 = np.zeros((1, 1), dtype=np.float32)
    cs1 = build_clade_structure(pw1, clade_thres=0.20, auto_ratio=0.20)
    ct1 = pack_clade_tensors(cs1, torch.device("cpu"))

    model = CladeAxialMSA(
        dim=64, heads=4, layers=2, ffn=128, d_src=32, pool_heads=2, stats_dim=6,
        own_clade_mask_mode=mode,
    ).eval()

    b, l = 2, 32
    src16 = torch.randint(1, 5, (b, l, 16))
    src16[:, 10, :4] = MASK_ID
    tgt = src16[:, :, 0:1]
    tgt_sp = torch.zeros((b, 1), dtype=torch.long)
    tgt_st = torch.randn(b, 1, 6)
    mpos = (tgt == MASK_ID)

    with torch.no_grad():
        out_drop = model(
            tgt, src16, tgt_sp, ct16["clade_id"], ct16["clade_onehot"],
            ct16["in_clade_dist"], ct16["clade_dist"],
            target_mask_pos=mpos, target_stats=tgt_st,
            msa_drop_mask=torch.ones(b, dtype=torch.bool),
        )
        out_n1 = model(
            tgt, tgt, tgt_sp, ct1["clade_id"], ct1["clade_onehot"],
            ct1["in_clade_dist"], ct1["clade_dist"],
            target_mask_pos=mpos, target_stats=tgt_st,
            msa_drop_mask=None,
        )
    diff = float((out_drop - out_n1).abs().max())
    assert diff < 1e-5, f"msa_drop vs N=1 mismatch: {diff}"


def test_variable_n_generalization_1_to_447():
    """Exact same model weights forward cleanly across N=1, 16, 50, 100, and 447 species."""
    torch.manual_seed(3)
    model = CladeAxialMSA(dim=64, heads=4, layers=2, ffn=128, d_src=32, pool_heads=2)
    for n, t in [(1, 1), (16, 4), (50, 8), (100, 1), (447, 1)]:
        # Synthetic tree with ~min(n, 40) clades
        n_cl = min(n, 40)
        sz = [n // n_cl] * n_cl
        for k in range(n - sum(sz)):
            sz[k] += 1
        pw = _make_clustered_tree(sz, intra=0.05, inter=0.90)
        cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.20)
        ct = pack_clade_tensors(cs, torch.device("cpu"))
        src = torch.randint(0, 5, (1, 32, n))
        src[:, :, 0] = torch.randint(1, 5, (1, 32))
        tgt_sp = torch.arange(t, dtype=torch.long).unsqueeze(0)
        tgt = src[:, :, :t].clone()
        tgt[:, 16, 0] = MASK_ID
        src[:, 16, cs.clade_id == cs.clade_id[0]] = MASK_ID
        logits = model(
            tgt, src, tgt_sp, ct["clade_id"], ct["clade_onehot"],
            ct["in_clade_dist"], ct["clade_dist"],
            target_mask_pos=(tgt == MASK_ID),
        )
        assert logits.shape == (1, 32, t, 6)
        assert torch.isfinite(logits).all()
        if n == 50:
            loss = logits.pow(2).mean()
            loss.backward()
            grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            assert grad_ok


def test_make_clade_mlm_batch_zero_leak_under_bert_keep_unmasked():
    """Even for the 10% BERT keep-unmasked target positions, ALL members of target's
    clade MUST be MASK_ID in source_ids and target_mask_pos MUST be True."""
    torch.manual_seed(4)
    pw = _make_clustered_tree([5, 5, 5, 5, 5, 5], intra=0.05, inter=0.80)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.20)
    ct = pack_clade_tensors(cs, torch.device("cpu"))
    tokens = torch.randint(1, 5, (4, 64, 30))
    mb = make_clade_mlm_batch(
        tokens, ct["clade_id"], ct["clade_onehot"],
        num_targets=4, mlm_prob=0.20, span_prob=0.02, keep_unmasked_prob=0.30,
        source_drop_prob=0.50, mask_sources=True,
    )
    # Verify BERT keep-unmasked actually kept some supervised targets unmasked in target_ids
    kept_unmasked = mb["target_mask_pos"] & (mb["target_ids"] != MASK_ID)
    assert kept_unmasked.any()
    # Verify EVERY supervised (b, l, t) has ALL clade members masked (or GAP) in source_ids
    b, l, t = mb["target_mask_pos"].shape
    for bi in range(b):
        for ti in range(t):
            cid = int(ct["clade_id"][mb["target_species"][bi, ti]])
            members = torch.nonzero(ct["clade_id"] == cid, as_tuple=False).flatten()
            m_pos = torch.nonzero(mb["target_mask_pos"][bi, :, ti], as_tuple=False).flatten()
            if m_pos.numel() > 0:
                vals = mb["source_ids"][bi][m_pos][:, members]
                assert ((vals == MASK_ID) | (vals == GAP)).all()
    # Verify local_homology is 0-leak even when BERT kept true base in target_ids
    model = CladeAxialMSA(dim=32, heads=4, layers=2, ffn=64, d_src=16, pool_heads=2).eval()
    # Flip a kept-unmasked target base in tokens & target_ids -> wait: target_ids carries it in residual stream
    # (that's expected for BERT 10% unchanged); check specifically build_target_clade_local_homology!
    from metazoangpn.models.clade_axial import build_clade_evo_ctx, build_target_clade_local_homology
    tgt_pert = mb["target_ids"].clone()
    tgt_pert[kept_unmasked] = ((tgt_pert[kept_unmasked] % 4) + 1)
    lh1, fh1 = build_target_clade_local_homology(mb["target_ids"], mb["source_ids"], ct["clade_onehot"], target_mask_pos=mb["target_mask_pos"])
    lh2, fh2 = build_target_clade_local_homology(tgt_pert, mb["source_ids"], ct["clade_onehot"], target_mask_pos=mb["target_mask_pos"])
    assert float((lh1 - lh2).abs().max()) == 0.0
    assert float((fh1 - fh2).abs().max()) == 0.0

    # Also verify build_clade_evo_ctx has 0.0 leak at BERT 10% kept-unmasked positions AND bounds flank_agree in [0, 1]
    own_c = torch.nn.functional.one_hot(ct["clade_id"][mb["target_species"]], num_classes=cs.n_clades).bool()
    c_pres = torch.matmul((mb["source_ids"] != GAP).any(dim=1).float(), ct["clade_onehot"]) > 0.5
    tc_d = ct["clade_dist"][mb["target_species"]]
    ec1 = build_clade_evo_ctx(mb["target_ids"], mb["source_ids"], ct["clade_onehot"], own_c, c_pres, tc_d, target_mask_pos=mb["target_mask_pos"])
    ec2 = build_clade_evo_ctx(tgt_pert, mb["source_ids"], ct["clade_onehot"], own_c, c_pres, tc_d, target_mask_pos=mb["target_mask_pos"])
    assert float((ec1 - ec2).abs().max()) == 0.0
    assert float(ec1[..., 8].max()) <= 1.0 + 1e-6 and float(ec1[..., 8].min()) >= -1e-6
    # Verify clade-balancing: duplicating clade 1 (5 -> 10 members, 2x size) keeps clade 1's total vote at 1.0 (0.0 p4 shift!)
    pw_dup = _make_clustered_tree([5, 10, 5, 5, 5, 5], intra=0.05, inter=0.80)
    cs_dup = build_clade_structure(pw_dup, clade_thres=0.20, auto_ratio=0.20)
    ct_dup = pack_clade_tensors(cs_dup, torch.device("cpu"))
    src_dup = torch.cat([mb["source_ids"][:, :, :10], mb["source_ids"][:, :, 5:10], mb["source_ids"][:, :, 10:]], dim=2)
    tsp_0 = torch.zeros((4, 1), dtype=torch.long)
    ec_orig = build_clade_evo_ctx(mb["target_ids"][:, :, :1], mb["source_ids"], ct["clade_onehot"], torch.nn.functional.one_hot(ct["clade_id"][tsp_0], cs.n_clades).bool(), torch.matmul((mb["source_ids"] != GAP).any(dim=1).float(), ct["clade_onehot"]) > 0.5, ct["clade_dist"][tsp_0], target_mask_pos=mb["target_mask_pos"][:, :, :1])
    ec_dup = build_clade_evo_ctx(mb["target_ids"][:, :, :1], src_dup, ct_dup["clade_onehot"], torch.nn.functional.one_hot(ct_dup["clade_id"][tsp_0], cs_dup.n_clades).bool(), torch.matmul((src_dup != GAP).any(dim=1).float(), ct_dup["clade_onehot"]) > 0.5, ct_dup["clade_dist"][tsp_0], target_mask_pos=mb["target_mask_pos"][:, :, :1])
    assert float((ec_orig[..., :6] - ec_dup[..., :6]).abs().max()) < 1e-5


def test_absent_sister_and_unaligned_outgroup_invariance():
    """1) Adding unaligned all-GAP outgroup clades (e.g. N=10 -> N=40 with 30 all-GAP fish)
          must produce exact 0.0 logit shift (zero CrossAttention softmax dilution).
       2) Inside a present clade, adding an all-GAP missing-assembly sister must NOT
          dilute the pooled value representation (only pres_frac reflects occupancy).
       3) Primate-only window (all non-own clades all-GAP) matches N=1 single-seq pass."""
    torch.manual_seed(11)
    model = CladeAxialMSA(dim=64, heads=4, layers=2, ffn=128, d_src=32, pool_heads=2, own_clade_mask_mode="all_pos").eval()

    # 1. Outgroup-addition invariance: 10 present species (3 clades) vs +15 all-GAP outgroups (5 extra clades)
    pw10 = _make_clustered_tree([4, 3, 3], intra=0.05, inter=0.80)
    pw25 = _make_clustered_tree([4, 3, 3, 3, 3, 3, 3, 3], intra=0.05, inter=0.80)
    cs10 = build_clade_structure(pw10, clade_thres=0.20, auto_ratio=0.0)
    cs25 = build_clade_structure(pw25, clade_thres=0.20, auto_ratio=0.0)
    ct10 = pack_clade_tensors(cs10, torch.device("cpu"))
    ct25 = pack_clade_tensors(cs25, torch.device("cpu"))

    b, l = 2, 32
    src10 = torch.randint(1, 5, (b, l, 10))
    src10[:, 16, :4] = MASK_ID
    src25 = torch.cat([src10, torch.full((b, l, 15), GAP, dtype=src10.dtype)], dim=2)
    tgt = src10[:, :, 0:1]
    tgt_sp = torch.zeros((b, 1), dtype=torch.long)

    with torch.no_grad():
        out10 = model(tgt, src10, tgt_sp, ct10["clade_id"], ct10["clade_onehot"], ct10["in_clade_dist"], ct10["clade_dist"], target_mask_pos=(tgt == MASK_ID))
        out25 = model(tgt, src25, tgt_sp, ct25["clade_id"], ct25["clade_onehot"], ct25["in_clade_dist"], ct25["clade_dist"], target_mask_pos=(tgt == MASK_ID))
    assert float((out10 - out25).abs().max()) < 1e-5

    # 2. Primate-only window (clades 1..2 all-GAP) matches N=1 single-sequence mode
    src_prim_only = src10.clone()
    src_prim_only[:, :, 4:] = GAP
    pw1 = np.zeros((1, 1), dtype=np.float32)
    ct1 = pack_clade_tensors(build_clade_structure(pw1, clade_thres=0.20, auto_ratio=0.0), torch.device("cpu"))
    with torch.no_grad():
        out_prim = model(tgt, src_prim_only, tgt_sp, ct10["clade_id"], ct10["clade_onehot"], ct10["in_clade_dist"], ct10["clade_dist"], target_mask_pos=(tgt == MASK_ID))
        out_n1 = model(tgt, tgt, tgt_sp, ct1["clade_id"], ct1["clade_onehot"], ct1["in_clade_dist"], ct1["clade_dist"], target_mask_pos=(tgt == MASK_ID))
    assert float((out_prim - out_n1).abs().max()) < 1e-5

    # 3. Verify backward pass has zero NaNs even when all non-own clades are all-GAP
    model.train()
    out_tr = model(tgt, src_prim_only, tgt_sp, ct10["clade_id"], ct10["clade_onehot"], ct10["in_clade_dist"], ct10["clade_dist"], target_mask_pos=(tgt == MASK_ID))
    out_tr.pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_gap_insertion_invariance_and_clean_all_pos_sources():
    """Verify the 5 first-principles upgrades:
    1) Inserting 48 arbitrary MSA GAP columns into an 80-bp window causes 0.0 shift
       in ungapped convs, tc_local, tc_flank, and clade_evo_ctx, and 100% homology gives
       local_ov == 1.0 and flank_ov == 1.0 regardless of gap rate or MLM mask rate!
    2) all_pos mode with mask_sources=False leaves 0 MASK_ID tokens in source_ids while
       maintaining exact 0.0 adversarial leakage even if ALL 128 bases of sister primates are flipped!
    3) in_clade_min_dist separates near-duplicate sisters from basal clade members.
    """
    from metazoangpn.models.clade_axial import (
        DepthwiseGatedConvBlock,
        apply_ungapped_conv_blocks,
        build_clade_evo_ctx,
        build_target_clade_local_homology,
    )

    torch.manual_seed(21)
    # Sub-clade de-duplication distances: species 0 & 1 are near-duplicates (0.01), species 2 is basal (0.16)
    pw6 = np.array([
        [0.00, 0.01, 0.16, 0.80, 0.80, 0.80],
        [0.01, 0.00, 0.16, 0.80, 0.80, 0.80],
        [0.16, 0.16, 0.00, 0.80, 0.80, 0.80],
        [0.80, 0.80, 0.80, 0.00, 0.06, 0.80],
        [0.80, 0.80, 0.80, 0.06, 0.00, 0.80],
        [0.80, 0.80, 0.80, 0.80, 0.80, 0.00],
    ], dtype=np.float32)
    cs6 = build_clade_structure(pw6, clade_thres=0.20, auto_ratio=0.0)
    assert cs6.n_clades == 3
    assert np.isclose(cs6.in_clade_min_dist[0], 0.01, atol=1e-5)
    assert np.isclose(cs6.in_clade_min_dist[2], 0.16, atol=1e-5)
    ct6 = pack_clade_tensors(cs6, torch.device("cpu"))

    # 1. Exact gap-insertion invariance (80-bp gap-free vs 128-col with 48 scattered MSA gap cols)
    b, l_ug, l_msa, n = 2, 80, 128, 6
    tok_ug = torch.randint(1, 5, (b, l_ug, n))
    # Make clade 1 identical to target 0 so true homology is 1.000
    tok_ug[:, :, 3] = tok_ug[:, :, 0]
    tok_ug[:, :, 4] = tok_ug[:, :, 0]

    keep_cols = torch.sort(torch.randperm(l_msa)[:l_ug]).values  # 80 scattered column indices inside 128
    tok_msa = torch.full((b, l_msa, n), GAP, dtype=tok_ug.dtype)
    tok_msa[:, keep_cols, :] = tok_ug

    mpos_ug = torch.zeros((b, l_ug, 1), dtype=torch.bool)
    mpos_ug[:, [10, 25, 40, 55, 70], 0] = True
    mpos_msa = torch.zeros((b, l_msa, 1), dtype=torch.bool)
    mpos_msa[:, keep_cols, :] = mpos_ug

    # Ungapped conv invariance
    blks = torch.nn.ModuleList([DepthwiseGatedConvBlock(32, kernel_size=7, dilation=1), DepthwiseGatedConvBlock(32, kernel_size=7, dilation=2)]).eval()
    emb = torch.nn.Embedding(6, 32)
    with torch.no_grad():
        y_ug = apply_ungapped_conv_blocks(emb(tok_ug[:, :, 0]), tok_ug[:, :, 0] != GAP, blks)
        y_msa = apply_ungapped_conv_blocks(emb(tok_msa[:, :, 0]), tok_msa[:, :, 0] != GAP, blks)
    assert float((y_ug - y_msa[:, keep_cols, :]).abs().max()) < 1e-5

    # Homology & evo_ctx invariance + local_ov == 1.0 & flank_ov == 1.0 check
    lh_ug, fh_ug = build_target_clade_local_homology(tok_ug[:, :, :1], tok_ug, ct6["clade_onehot"], target_mask_pos=mpos_ug)
    lh_msa, fh_msa = build_target_clade_local_homology(tok_msa[:, :, :1], tok_msa, ct6["clade_onehot"], target_mask_pos=mpos_msa)
    assert float((lh_ug - lh_msa).abs().max()) < 1e-5
    assert float((fh_ug - fh_msa[:, keep_cols]).abs().max()) < 1e-5
    # Clade 1 is 100% homologous to target 0 -> local_ov and interior flank_ov MUST be 1.000 (not ~0.52!)
    assert torch.allclose(lh_msa[:, 0, 1, :], torch.ones_like(lh_msa[:, 0, 1, :]), atol=1e-5)
    assert torch.allclose(fh_msa[:, keep_cols[40], 0, 1, :], torch.ones(b, 2), atol=1e-5)

    own_c = torch.nn.functional.one_hot(ct6["clade_id"][torch.zeros((b, 1), dtype=torch.long)], cs6.n_clades).bool()
    c_pres = torch.ones((b, cs6.n_clades), dtype=torch.bool)
    tc_d = ct6["clade_dist"][torch.zeros((b, 1), dtype=torch.long)]
    ec_ug = build_clade_evo_ctx(tok_ug[:, :, :1], tok_ug, ct6["clade_onehot"], own_c, c_pres, tc_d, target_mask_pos=mpos_ug)
    ec_msa = build_clade_evo_ctx(tok_msa[:, :, :1], tok_msa, ct6["clade_onehot"], own_c, c_pres, tc_d, target_mask_pos=mpos_msa)
    assert float((ec_ug - ec_msa[:, :, keep_cols, :]).abs().max()) < 1e-5

    # 2. Clean all_pos training batch: 0 MASK_ID in source_ids + 0.0 leak when sister primates flip across ALL columns!
    mb_clean = make_clade_mlm_batch(tok_ug, ct6["clade_id"], ct6["clade_onehot"], num_targets=2, mask_sources=False)
    assert int((mb_clean["source_ids"] == MASK_ID).sum().item()) == 0

    model = CladeAxialMSA(dim=64, heads=4, layers=3, ffn=128, d_src=32, pool_heads=2, own_clade_mask_mode="all_pos").eval()
    src_b = tok_ug.clone()
    # Flip EVERY column 0..79 of sisters 1 and 2 in clade 0, and flip masked positions of target 0 in source_ids!
    src_b[:, :, 1:3] = ((src_b[:, :, 1:3] % 4) + 1)
    src_b[:, [10, 40], 0] = ((src_b[:, [10, 40], 0] % 4) + 1)
    tgt_0 = tok_ug[:, :, :1].clone()
    tgt_0[:, [10, 40], 0] = MASK_ID
    tsp = torch.zeros((b, 1), dtype=torch.long)
    with torch.no_grad():
        la = model(tgt_0, tok_ug, tsp, ct6["clade_id"], ct6["clade_onehot"], ct6["in_clade_dist"], ct6["clade_dist"], in_clade_min_dist=ct6["in_clade_min_dist"], target_mask_pos=(tgt_0 == MASK_ID))
        lb = model(tgt_0, src_b, tsp, ct6["clade_id"], ct6["clade_onehot"], ct6["in_clade_dist"], ct6["clade_dist"], in_clade_min_dist=ct6["in_clade_min_dist"], target_mask_pos=(tgt_0 == MASK_ID))
    assert float((la - lb).abs().max()) == 0.0



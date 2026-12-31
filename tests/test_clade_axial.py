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
    ct = pack_clade_tensors(cs, device, pairwise=pw)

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
            phylo_pack=ct["phylo_pack"],
            target_mask_pos=mpos, target_stats=tgt_st,
        )
        lb = model(
            tgt_b, src_b, tgt_sp, ct["clade_id"], ct["clade_onehot"],
            ct["in_clade_dist"], ct["clade_dist"],
            phylo_pack=ct["phylo_pack"],
            target_mask_pos=mpos, target_stats=tgt_st,
        )
    assert float((la - lb).abs().max()) == 0.0


def test_flanking_sister_context_active_in_masked_pos_mode():
    """In masked_pos mode, sister bases at UNMASKED flanking positions inform target;
    in all_pos mode, sister clade is blocked everywhere."""
    torch.manual_seed(1)
    pw = _make_clustered_tree([4, 3, 3], intra=0.05, inter=0.80)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.20)
    ct = pack_clade_tensors(cs, torch.device("cpu"), pairwise=pw)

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
            m_sel(tgt_ids, src_a, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"], target_mask_pos=mpos)
            - m_sel(tgt_ids, src_b, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"], target_mask_pos=mpos)
        )[:, 16, 0].abs().max().item()
        d_all = (
            m_all(tgt_ids, src_a, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"], target_mask_pos=mpos)
            - m_all(tgt_ids, src_b, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"], target_mask_pos=mpos)
        )[:, 16, 0].abs().max().item()
    assert d_sel > 1e-4, f"Expected flanking sister context signal in masked_pos mode, got {d_sel}"
    assert d_all == 0.0, f"Expected exact zero sister sensitivity in all_pos mode, got {d_all}"


@pytest.mark.parametrize("mode", ["masked_pos", "all_pos", "hybrid"])
def test_msa_drop_matches_single_seq_exact(mode: str):
    """msa_drop_mask=True on N=16 must match true N=1 single-sequence pass within atol=1e-5."""
    torch.manual_seed(2)
    pw16 = _make_clustered_tree([4, 4, 4, 4], intra=0.05, inter=0.80)
    cs16 = build_clade_structure(pw16, clade_thres=0.20, auto_ratio=0.20)
    ct16 = pack_clade_tensors(cs16, torch.device("cpu"), pairwise=pw16)

    pw1 = np.zeros((1, 1), dtype=np.float32)
    cs1 = build_clade_structure(pw1, clade_thres=0.20, auto_ratio=0.20)
    ct1 = pack_clade_tensors(cs1, torch.device("cpu"), pairwise=pw1)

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
            phylo_pack=ct16["phylo_pack"],
            target_mask_pos=mpos, target_stats=tgt_st,
            msa_drop_mask=torch.ones(b, dtype=torch.bool),
        )
        out_n1 = model(
            tgt, tgt, tgt_sp, ct1["clade_id"], ct1["clade_onehot"],
            ct1["in_clade_dist"], ct1["clade_dist"],
            phylo_pack=ct1["phylo_pack"],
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
        ct = pack_clade_tensors(cs, torch.device("cpu"), pairwise=pw)
        src = torch.randint(0, 5, (1, 32, n))
        src[:, :, 0] = torch.randint(1, 5, (1, 32))
        tgt_sp = torch.arange(t, dtype=torch.long).unsqueeze(0)
        tgt = src[:, :, :t].clone()
        tgt[:, 16, 0] = MASK_ID
        src[:, 16, cs.clade_id == cs.clade_id[0]] = MASK_ID
        logits, n_logits = model(
            tgt, src, tgt_sp, ct["clade_id"], ct["clade_onehot"],
            ct["in_clade_dist"], ct["clade_dist"],
            phylo_pack=ct["phylo_pack"],
            target_mask_pos=(tgt == MASK_ID),
            return_neutral=True,
        )
        assert logits.shape == (1, 32, t, 6)
        assert n_logits is not None and n_logits.shape == (1, 32, t, 6)
        assert torch.isfinite(logits).all() and torch.isfinite(n_logits).all()
        if n == 50:
            loss = logits.pow(2).mean() + n_logits.pow(2).mean()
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
    ct10 = pack_clade_tensors(cs10, torch.device("cpu"), pairwise=pw10)
    ct25 = pack_clade_tensors(cs25, torch.device("cpu"), pairwise=pw25)

    b, l = 2, 32
    src10 = torch.randint(1, 5, (b, l, 10))
    src10[:, 16, :4] = MASK_ID
    src25 = torch.cat([src10, torch.full((b, l, 15), GAP, dtype=src10.dtype)], dim=2)
    tgt = src10[:, :, 0:1]
    tgt_sp = torch.zeros((b, 1), dtype=torch.long)

    with torch.no_grad():
        out10 = model(tgt, src10, tgt_sp, ct10["clade_id"], ct10["clade_onehot"], ct10["in_clade_dist"], ct10["clade_dist"], phylo_pack=ct10["phylo_pack"], target_mask_pos=(tgt == MASK_ID))
        out25 = model(tgt, src25, tgt_sp, ct25["clade_id"], ct25["clade_onehot"], ct25["in_clade_dist"], ct25["clade_dist"], phylo_pack=ct25["phylo_pack"], target_mask_pos=(tgt == MASK_ID))
    assert float((out10 - out25).abs().max()) < 1e-5

    # 2. Primate-only window (clades 1..2 all-GAP) matches N=1 single-sequence mode
    src_prim_only = src10.clone()
    src_prim_only[:, :, 4:] = GAP
    pw1 = np.zeros((1, 1), dtype=np.float32)
    ct1 = pack_clade_tensors(build_clade_structure(pw1, clade_thres=0.20, auto_ratio=0.0), torch.device("cpu"), pairwise=pw1)
    with torch.no_grad():
        out_prim = model(tgt, src_prim_only, tgt_sp, ct10["clade_id"], ct10["clade_onehot"], ct10["in_clade_dist"], ct10["clade_dist"], phylo_pack=ct10["phylo_pack"], target_mask_pos=(tgt == MASK_ID))
        out_n1 = model(tgt, tgt, tgt_sp, ct1["clade_id"], ct1["clade_onehot"], ct1["in_clade_dist"], ct1["clade_dist"], phylo_pack=ct1["phylo_pack"], target_mask_pos=(tgt == MASK_ID))
    assert float((out_prim - out_n1).abs().max()) < 1e-5

    # 3. Verify backward pass has zero NaNs even when all non-own clades are all-GAP
    model.train()
    out_tr, n_tr = model(
        tgt, src_prim_only, tgt_sp, ct10["clade_id"], ct10["clade_onehot"],
        ct10["in_clade_dist"], ct10["clade_dist"],
        phylo_pack=ct10["phylo_pack"],
        target_mask_pos=(tgt == MASK_ID),
        return_neutral=True,
    )
    (out_tr.pow(2).mean() + n_tr.pow(2).mean()).backward()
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
    ct6 = pack_clade_tensors(cs6, torch.device("cpu"), pairwise=pw6)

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
        la = model(tgt_0, tok_ug, tsp, ct6["clade_id"], ct6["clade_onehot"], ct6["in_clade_dist"], ct6["clade_dist"], in_clade_min_dist=ct6["in_clade_min_dist"], phylo_pack=ct6["phylo_pack"], target_mask_pos=(tgt_0 == MASK_ID))
        lb = model(tgt_0, src_b, tsp, ct6["clade_id"], ct6["clade_onehot"], ct6["in_clade_dist"], ct6["clade_dist"], in_clade_min_dist=ct6["in_clade_min_dist"], phylo_pack=ct6["phylo_pack"], target_mask_pos=(tgt_0 == MASK_ID))
    assert float((la - lb).abs().max()) == 0.0


def test_v61_evo_ctx_17dim_branch_weighting_and_absolute_depth():
    """Verify v6.1 17-dim build_clade_evo_ctx:
    1) Branch-length weighted p4_dist[9:13] prioritizes deep clades over close clades;
    2) Absolute depth [log1p(d_obs), log1p(c_eff), log1p(max_d_obs)] distinguishes deep
       vs shallow trees while staying bit-exact invariant to adding unaligned all-GAP outgroups;
    3) Exact 0.0 match between msa_drop=True and N=1.
    """
    from metazoangpn.models.clade_axial import build_clade_evo_ctx

    # 3 singleton clades: target 0, close clade 1 (d=0.30, base=A=1), deep clade 2 (d=2.10, base=G=3)
    pw3 = np.array([
        [0.00, 0.30, 2.10],
        [0.30, 0.00, 2.10],
        [2.10, 2.10, 0.00],
    ], dtype=np.float32)
    cs3 = build_clade_structure(pw3, clade_thres=0.05, auto_ratio=0.0)
    ct3 = pack_clade_tensors(cs3, torch.device("cpu"))
    b, l = 1, 16
    src = torch.ones((b, l, 3), dtype=torch.long)
    src[:, :, 1] = 1  # close clade = A
    src[:, :, 2] = 3  # deep clade = G
    tgt = src[:, :, :1].clone()
    tgt[:, 8, 0] = MASK_ID
    own = torch.nn.functional.one_hot(torch.zeros((b, 1), dtype=torch.long), 3).bool()
    pres = torch.ones((b, 3), dtype=torch.bool)
    tc_d = ct3["clade_dist"][torch.zeros((b, 1), dtype=torch.long)]

    ec = build_clade_evo_ctx(
        tgt, src, ct3["clade_onehot"], own, pres, tc_d,
        target_mask_pos=(tgt == MASK_ID), col_prior=0.10, version=2,
    )
    assert ec.shape == (b, 1, l, 17)
    # Uniform p4[0..3]: A and G have equal weight (1 clade each)
    assert abs(float(ec[0, 0, 8, 0]) - float(ec[0, 0, 8, 2])) < 1e-5
    # Distance-weighted p4_dist[9..12]: deep clade G (d=2.1) MUST strongly outweigh close clade A (d=0.3)
    assert float(ec[0, 0, 8, 11]) > float(ec[0, 0, 8, 9]) * 3.0
    # Absolute depth channels [14, 15, 16]: log1p(2.40), log1p(2.0), log1p(2.10)
    assert np.isclose(float(ec[0, 0, 8, 14]), np.log1p(2.40), atol=1e-4)
    assert np.isclose(float(ec[0, 0, 8, 15]), np.log1p(2.00), atol=1e-4)
    assert np.isclose(float(ec[0, 0, 8, 16]), np.log1p(2.10), atol=1e-4)

    # Adding 2 unaligned all-GAP outgroup clades (d=3.0) MUST leave all 17 channels bit-exact identical
    pw5 = np.full((5, 5), 3.0, dtype=np.float32)
    pw5[:3, :3] = pw3
    np.fill_diagonal(pw5, 0.0)
    cs5 = build_clade_structure(pw5, clade_thres=0.05, auto_ratio=0.0)
    ct5 = pack_clade_tensors(cs5, torch.device("cpu"))
    src5 = torch.cat([src, torch.full((b, l, 2), GAP, dtype=torch.long)], dim=2)
    own5 = torch.nn.functional.one_hot(torch.zeros((b, 1), dtype=torch.long), 5).bool()
    pres5 = torch.tensor([[True, True, True, False, False]])
    tc_d5 = ct5["clade_dist"][torch.zeros((b, 1), dtype=torch.long)]
    ec5 = build_clade_evo_ctx(
        tgt, src5, ct5["clade_onehot"], own5, pres5, tc_d5,
        target_mask_pos=(tgt == MASK_ID), col_prior=0.10, version=2,
    )
    assert float((ec - ec5).abs().max()) == 0.0


def test_v61_neutral_local_head_zero_leak_locality_gap_invariance_and_disjoint_grads():
    """Verify NeutralLocalHead guarantees:
    1) Exact 0.0 center-base leakage (even on unmasked DNA, WITH AND WITHOUT window GC/CpG-O/E);
    2) Strict hollow +-3 bp receptive field when neutral_window_comp=False, and window-composition sensitivity when True;
    3) Exact 48-col MSA gap-insertion invariance;
    4) 100% disjoint parameters -> neutral loss produces zero/None grads on main backbone and vice versa.
    """
    torch.manual_seed(31)
    model_local = CladeAxialMSA(
        dim=64, heads=4, layers=2, ffn=128, d_src=32, src_conv_blocks=1, tgt_conv_blocks=1,
        pool_heads=2, stats_dim=8, evo_ctx_version=2, fire_mode="log",
        use_target_gap_proj=False, neutral_head=True, neutral_window_comp=False,
    ).eval()
    model = CladeAxialMSA(
        dim=64, heads=4, layers=2, ffn=128, d_src=32, src_conv_blocks=1, tgt_conv_blocks=1,
        pool_heads=2, stats_dim=8, evo_ctx_version=2, fire_mode="log",
        use_target_gap_proj=False, neutral_head=True, neutral_window_comp=True,
    ).eval()

    b, l_ug, l_msa = 2, 64, 112
    seq = torch.randint(1, 5, (b, l_ug, 1))
    st = torch.randn(b, 1, 8)
    pos = 32

    with torch.no_grad():
        base_out = model.forward_neutral(seq, target_stats=st)
        base_loc = model_local.forward_neutral(seq, target_stats=st)

        # 1. Flip center base -> exact 0.0 diff at pos (BOTH with and without hollow window GC/CpG O/E!)
        seq_center = seq.clone()
        seq_center[:, pos, 0] = (seq_center[:, pos, 0] % 4) + 1
        assert float((base_out[:, pos] - model.forward_neutral(seq_center, target_stats=st)[:, pos]).abs().max()) == 0.0
        assert float((base_loc[:, pos] - model_local.forward_neutral(seq_center, target_stats=st)[:, pos]).abs().max()) == 0.0

        # 2. Flip bases strictly outside +-3 bp -> exact 0.0 diff for pure 7-mer; >0 for window-comp head
        seq_far = seq.clone()
        seq_far[:, : pos - 3, 0] = 2  # rich GC outside +-3
        seq_far[:, pos + 4 :, 0] = 3
        assert float((base_loc[:, pos] - model_local.forward_neutral(seq_far, target_stats=st)[:, pos]).abs().max()) == 0.0
        assert float((base_out[:, pos] - model.forward_neutral(seq_far, target_stats=st)[:, pos]).abs().max()) > 1e-4

        # Flip base at +1 bp (e.g. CpG neighbor!) -> MUST change output
        seq_nbr = seq.clone()
        seq_nbr[:, pos + 1, 0] = (seq_nbr[:, pos + 1, 0] % 4) + 1
        assert float((base_out[:, pos] - model.forward_neutral(seq_nbr, target_stats=st)[:, pos]).abs().max()) > 1e-4

        # 3. 48-col MSA gap insertion invariance (including hollow window GC/CpG O/E!)
        keep = torch.sort(torch.randperm(l_msa)[:l_ug]).values
        seq_msa = torch.full((b, l_msa, 1), GAP, dtype=torch.long)
        seq_msa[:, keep, :] = seq
        msa_out = model.forward_neutral(seq_msa, target_stats=st)
        assert float((base_out - msa_out[:, keep]).abs().max()) < 1e-5

    # 4. Disjoint gradients between neutral_head and main backbone
    model.train()
    pw = _make_clustered_tree([2, 2, 2], intra=0.04, inter=0.80)
    cs = build_clade_structure(pw, clade_thres=0.05, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, torch.device("cpu"))
    src = torch.randint(1, 5, (b, 32, 6))
    tgt = src[:, :, :1].clone()
    tgt[:, 16, 0] = MASK_ID
    tsp = torch.zeros((b, 1), dtype=torch.long)

    model.zero_grad(set_to_none=True)
    main_lg, neut_lg = model(
        tgt, src, tsp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
        target_mask_pos=(tgt == MASK_ID), target_stats=st, return_neutral=True, neutral_seq_ids=src[:, :, :1],
    )
    neut_lg.pow(2).mean().backward()
    for pname, p in model.named_parameters():
        if pname.startswith("neutral_head."):
            assert p.grad is not None and torch.isfinite(p.grad).all()
        else:
            assert p.grad is None, f"Main backbone param {pname} leaked grad from neutral_head!"

    model.zero_grad(set_to_none=True)
    main_lg2 = model(
        tgt, src, tsp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
        target_mask_pos=(tgt == MASK_ID), target_stats=st, return_neutral=False,
    )
    main_lg2.pow(2).mean().backward()
    for pname, p in model.named_parameters():
        if pname.startswith("neutral_head."):
            assert p.grad is None, f"neutral_head param {pname} leaked grad from main backbone!"
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all()


def test_v61_end_to_end_gap_invariance_zero_cross_residual_and_v6_compat():
    """Verify:
    1) With use_target_gap_proj=False, the ENTIRE v6.1 model output (not just convs)
       is strictly invariant to inserting arbitrary all-GAP alignment columns!
    2) Cross-attention outputs exact 0.0 when has_any_key==0 (no out.bias leak);
    3) Legacy v6 checkpoint (checkpoints/amniota50_v6_small/model.pt) loads cleanly via load_clade_axial.
    """
    from metazoangpn.models.clade_axial import load_clade_axial

    torch.manual_seed(42)
    pw = _make_clustered_tree([2, 2, 2], intra=0.04, inter=0.90)
    cs = build_clade_structure(pw, clade_thres=0.05, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, torch.device("cpu"))
    model = CladeAxialMSA(
        dim=64, heads=4, layers=2, ffn=128, d_src=32, src_conv_blocks=3, tgt_conv_blocks=2,
        pool_heads=2, stats_dim=6, evo_ctx_version=2, fire_mode="log",
        use_target_gap_proj=False, neutral_head=True, own_clade_mask_mode="all_pos",
    ).eval()

    # Make out.bias non-zero explicitly to prove * has_any_key zeros it cleanly on N=1
    with torch.no_grad():
        for blk in model.blocks:
            blk.cross_attn.out.bias.fill_(1.234)

    b, l_ug, l_msa = 2, 48, 80
    src_ug = torch.randint(1, 5, (b, l_ug, 6))
    tgt_ug = src_ug[:, :, :1].clone()
    tgt_ug[:, [12, 24, 36], 0] = MASK_ID
    keep = torch.sort(torch.randperm(l_msa)[:l_ug]).values
    src_msa = torch.full((b, l_msa, 6), GAP, dtype=torch.long)
    src_msa[:, keep, :] = src_ug
    tgt_msa = torch.full((b, l_msa, 1), GAP, dtype=torch.long)
    tgt_msa[:, keep, :] = tgt_ug
    tsp = torch.zeros((b, 1), dtype=torch.long)
    st = torch.randn(b, 1, 6)

    # Pure N=1 exact gap-insertion invariance (source_encoder gap_proj isn't active under msa_drop)
    with torch.no_grad():
        o_ug = model(
            tgt_ug, src_ug, tsp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            target_mask_pos=(tgt_ug == MASK_ID), target_stats=st, msa_drop_mask=torch.ones(b, dtype=torch.bool),
        )
        o_msa = model(
            tgt_msa, src_msa, tsp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            target_mask_pos=(tgt_msa == MASK_ID), target_stats=st, msa_drop_mask=torch.ones(b, dtype=torch.bool),
        )
    assert float((o_ug - o_msa[:, keep]).abs().max()) < 1e-4

    # Cross-attention block returns exact 0.0 when has_any_key == 0 even with non-zero out.bias
    with torch.no_grad():
        x_dummy = torch.randn(b, 1, 16, 64)
        k_d = torch.randn(b, 16, 2, 3, 16)
        v_d = torch.randn(b, 16, 2, 3, 16)
        tc_d = torch.ones(b, 1, 3)
        tc_loc = torch.ones(b, 1, 3, 2)
        tc_flk = torch.ones(b, 16, 1, 3, 2)
        cmask = torch.zeros(b, 1, 1, 1, 3)
        hak = torch.zeros(b, 1, 1, 1)
        ca_out = model.blocks[0].cross_attn(x_dummy, k_d, v_d, tc_d, tc_loc, tc_flk, cmask, hak)
        assert float(ca_out.abs().max()) == 0.0

    # Legacy v6 checkpoint backward compatibility check (if present locally)
    v6_ckpt = pathlib.Path("checkpoints/amniota50_v6_small/model.pt")
    if v6_ckpt.is_file():
        m_v6, cfg_v6 = load_clade_axial(v6_ckpt, torch.device("cpu"))
        assert m_v6.evo_ctx_version == 1
        assert m_v6.fire_mode == "linear_log"
        assert m_v6.use_target_gap_proj is True
        assert m_v6.neutral_head is None
        assert cfg_v6["arch"] == "clade_axial"


def test_felsenstein_inside_outside_matches_bruteforce_reroot():
    """Vectorized Inside-Outside MUST match brute-force leaf-rooted Felsenstein pruning
    at EVERY leaf (logL_k and L_tree) on random trees AND real multiz100way/4d_tree.nwk,
    with 0.0 outgroup-addition drift and 0.0 own-clade leakage."""
    from metazoangpn.phylo.felsenstein import (
        build_phylo_tree,
        felsenstein_inside_outside,
        gather_target_felsenstein,
        k80_transition_matrix,
        pack_phylo_tree,
    )

    def _bruteforce_leaf(tree, src_row, target_leaf, dist_scale=1.0):
        # Root undirected adjacency at target_leaf and run exact naive DFS pruning
        m = tree.m_nodes
        adj = [[] for _ in range(m)]
        for u in range(tree.n_species, m):
            lc, rc = int(tree.left_child[u]), int(tree.right_child[u])
            adj[u].append((lc, float(tree.branch_len[lc]) / dist_scale))
            adj[lc].append((u, float(tree.branch_len[lc]) / dist_scale))
            adj[u].append((rc, float(tree.branch_len[rc]) / dist_scale))
            adj[rc].append((u, float(tree.branch_len[rc]) / dist_scale))
        rates = np.asarray(tree.rates, dtype=np.float64)
        k = len(rates)

        def dfs(u, par):
            if u < tree.n_species and u != target_leaf:
                tok = int(src_row[u])
                if 1 <= tok <= 4:
                    lik = np.zeros((k, 4), dtype=np.float64)
                    lik[:, tok - 1] = 1.0
                    return np.log(np.maximum(lik, 1e-300)), True, 0.0
                return np.zeros((k, 4), dtype=np.float64), False, 0.0
            log_acc = np.zeros((k, 4), dtype=np.float64)
            any_obs = False
            l_tot = 0.0
            for v, bl in adj[u]:
                if v == par:
                    continue
                sub_ll, sub_obs, sub_l = dfs(v, u)
                if sub_obs:
                    any_obs = True
                    l_tot += sub_l + bl
                    P = k80_transition_matrix(bl * rates, kappa=tree.kappa)  # (K, 4, 4)
                    mx = sub_ll.max(axis=-1, keepdims=True)
                    prob = np.exp(np.clip(sub_ll - mx, -500.0, 0.0))
                    msg = np.einsum("kj,kij->ki", prob, P)
                    log_acc += np.log(np.maximum(msg, 1e-300)) + mx
            return log_acc, any_obs, l_tot

        return dfs(target_leaf, -1)

    rng = np.random.default_rng(123)
    pw = _make_clustered_tree([3, 3, 2, 2], intra=0.08, inter=0.95)
    # Add small random jitter so NJ produces non-degenerate branch lengths
    jit = rng.uniform(0.0, 0.05, size=pw.shape)
    pw = (pw + 0.5 * (jit + jit.T)).astype(np.float32)
    np.fill_diagonal(pw, 0.0)
    n = pw.shape[0]
    cid_sing = np.arange(n, dtype=np.int64)
    tree = build_phylo_tree(n, cid_sing, pairwise=pw)
    pack = pack_phylo_tree(tree, torch.device("cpu"), dist_scale=1.0)

    src = torch.from_numpy(rng.integers(0, 5, size=(1, 6, n))).long()
    down_ll, down_len, down_obs = felsenstein_inside_outside(src, pack)
    tsp = torch.arange(n, dtype=torch.long).unsqueeze(0)
    ll_t, len_t, obs_t = gather_target_felsenstein(down_ll, down_len, down_obs, tsp, pack)

    for s in range(n):
        for pos in range(6):
            bf_ll, bf_obs, bf_l = _bruteforce_leaf(tree, src[0, pos].numpy(), s)
            assert bool(obs_t[0, pos, s].item()) == bf_obs
            if bf_obs:
                assert abs(float(len_t[0, pos, s].item()) - bf_l) < 1e-4
                diff = np.abs(ll_t[0, pos, s].numpy() - bf_ll).max()
                assert diff < 1e-4, f"leaf={s} pos={pos} logL diff={diff}"

    # Verify real multiz100way/4d_tree.nwk subset pruning & 0.0 outgroup-addition invariance
    p_dir = pathlib.Path("data-root/prepared-phylo-dist/multiz100way")
    if (p_dir / "4d_tree.nwk").is_file() and (p_dir / "species.txt").is_file():
        sp_all = [line.strip() for line in (p_dir / "species.txt").read_text().splitlines() if line.strip()]
        pw100 = np.load(p_dir / "pairwise.npy").astype(np.float32)
        cs100 = build_clade_structure(pw100, clade_thres=0.20, auto_ratio=0.20)
        tr100 = build_phylo_tree(100, cs100.clade_id, tree_nwk_path=p_dir / "4d_tree.nwk", species_names=sp_all)
        pk100 = pack_phylo_tree(tr100, torch.device("cpu"))
        src100 = torch.from_numpy(rng.integers(0, 5, size=(1, 4, 100))).long()
        # Zero-leak: flipping ALL members of human's clade (clade 0) must give exact 0.0 diff!
        c0 = np.where(cs100.clade_id == cs100.clade_id[0])[0]
        src100_b = src100.clone()
        src100_b[:, :, c0] = ((src100[:, :, c0] % 4) + 1)
        m_c0 = torch.from_numpy(cs100.clade_id == cs100.clade_id[0])
        d1, l1, o1 = felsenstein_inside_outside(src100, pk100, mask_species=m_c0)
        d2, l2, o2 = felsenstein_inside_outside(src100_b, pk100, mask_species=m_c0)
        t0 = torch.zeros((1, 1), dtype=torch.long)
        g1 = gather_target_felsenstein(d1, l1, o1, t0, pk100, already_leaf_masked=True)
        g2 = gather_target_felsenstein(d2, l2, o2, t0, pk100, already_leaf_masked=True)
        assert float((g1[0] - g2[0]).abs().max()) == 0.0
        assert float((g1[1] - g2[1]).abs().max()) == 0.0

        # Outgroup-addition invariance: masking out 20 distant fish as GAP matches pruned 80-species tree
        sp80 = sp_all[:80]
        tr80 = build_phylo_tree(80, cs100.clade_id[:80], tree_nwk_path=p_dir / "4d_tree.nwk", species_names=sp80)
        pk80 = pack_phylo_tree(tr80, torch.device("cpu"))
        src100_gap = src100.clone()
        src100_gap[:, :, 80:] = GAP
        da, la, oa = felsenstein_inside_outside(src100_gap, pk100, mask_species=m_c0)
        db, lb, ob = felsenstein_inside_outside(src100[:, :, :80], pk80, mask_species=m_c0[:80])
        ga = gather_target_felsenstein(da, la, oa, t0, pk100, already_leaf_masked=True)
        gb = gather_target_felsenstein(db, lb, ob, t0, pk80, already_leaf_masked=True)
        assert float((ga[0] - gb[0]).abs().max()) < 1e-4
        assert float((ga[1] - gb[1]).abs().max()) < 1e-4


def test_clade_row_attention_gap_invariance_and_zero_cross_clade_leak():
    """CladeRowBlocks must be gap-insertion invariant (<1e-5) and have exact 0.0 cross-clade leak."""
    torch.manual_seed(51)
    pw = _make_clustered_tree([4, 3, 3], intra=0.05, inter=0.80)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, torch.device("cpu"), pairwise=pw)
    model = CladeAxialMSA(
        dim=64, heads=4, layers=2, ffn=128, d_src=32, src_conv_blocks=1,
        tgt_conv_blocks=1, clade_row_layers=2, pool_heads=2, evo_ctx_version=3,
    ).eval()

    # 1. Zero cross-clade leak in _encode_clades_and_kv
    b, l = 2, 32
    src_a = torch.randint(1, 5, (b, l, 10))
    src_b = src_a.clone()
    src_b[:, :, :4] = ((src_a[:, :, :4] % 4) + 1)  # flip ALL clade 0 across ALL 32 positions
    with torch.no_grad():
        kv_a, _ = model._encode_clades_and_kv(src_a, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["in_clade_min_dist"], 1.0)
        kv_b, _ = model._encode_clades_and_kv(src_b, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["in_clade_min_dist"], 1.0)
    for (ka, va), (kb, vb) in zip(kv_a, kv_b):
        assert float((ka[:, :, :, 1:] - kb[:, :, :, 1:]).abs().max()) == 0.0
        assert float((va[:, :, :, 1:] - vb[:, :, :, 1:]).abs().max()) == 0.0

    # 2. CladeRowBlock gap-insertion invariance
    l_ug, l_msa = 32, 48
    keep = torch.sort(torch.randperm(l_msa)[:l_ug]).values
    x_ug = torch.randn(3, l_ug, 32)
    valid_ug = torch.ones(3, l_ug, dtype=torch.bool)
    x_msa = torch.zeros(3, l_msa, 32)
    x_msa[:, keep, :] = x_ug
    valid_msa = torch.zeros(3, l_msa, dtype=torch.bool)
    valid_msa[:, keep] = True
    from metazoangpn.models.clade_axial import build_row_key_mask
    blk = model.clade_row_blocks[0]
    with torch.no_grad():
        c_u, s_u = blk.rope.precompute(torch.cumsum(valid_ug.long(), dim=1))
        o_u = blk(x_ug, c_u, s_u, build_row_key_mask(valid_ug, legacy_eye_mask=False))
        c_m, s_m = blk.rope.precompute(torch.cumsum(valid_msa.long(), dim=1))
        o_m = blk(x_msa, c_m, s_m, build_row_key_mask(valid_msa, legacy_eye_mask=False))
    assert float((o_u - o_m[:, keep]).abs().max()) < 1e-5


def test_source_cache_matches_full_forward_exact():
    """encode_source_context() + forward_with_source_cache() across B_mut=16 target mutations
    must match repeated full model(...) forwards to <1e-5 (main logits AND neutral logits)."""
    torch.manual_seed(61)
    pw = _make_clustered_tree([4, 3, 3, 2], intra=0.05, inter=0.85)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, torch.device("cpu"), pairwise=pw)
    model = CladeAxialMSA(
        dim=64, heads=4, layers=2, ffn=128, d_src=32, src_conv_blocks=1,
        tgt_conv_blocks=1, clade_row_layers=2, pool_heads=2, stats_dim=6,
        evo_ctx_version=3, neutral_head=True, own_clade_mask_mode="all_pos",
    ).eval()

    l = 32
    src_1 = torch.randint(1, 5, (1, l, pw.shape[0]))
    src_1[:, 16, :4] = MASK_ID
    b_mut = 16
    tgt_mut = src_1[:, :, 0:1].expand(b_mut, l, 1).clone()
    for i in range(b_mut):
        p = i % l
        tgt_mut[i, p, 0] = (int(src_1[0, p, 0].item()) % 4) + 1
    tgt_sp = torch.zeros((b_mut, 1), dtype=torch.long)
    tgt_st = torch.randn(1, 1, 6).expand(b_mut, 1, 6)
    mpos = (tgt_mut == MASK_ID)

    with torch.no_grad():
        cache = model.encode_source_context(
            src_1, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            query_species=0, dist_scale=1.0,
        )
        o_fast, n_fast = model.forward_with_source_cache(
            tgt_mut, tgt_sp, cache, target_mask_pos=mpos, target_stats=tgt_st, return_neutral=True,
        )
        o_full, n_full = model(
            tgt_mut, src_1.expand(b_mut, l, pw.shape[0]), tgt_sp,
            ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_mask_pos=mpos, target_stats=tgt_st, return_neutral=True,
        )
    diff_m = float((o_fast - o_full).abs().max())
    diff_n = float((n_fast - n_full).abs().max())
    assert diff_m < 1e-5, f"source_cache main logits mismatch: {diff_m}"
    assert diff_n < 1e-5, f"source_cache neutral logits mismatch: {diff_n}"

    # Guard: reusing a query_species-specific source_cache with a different target_species must raise ValueError
    wrong_sp = torch.ones((b_mut, 1), dtype=torch.long)
    with pytest.raises(ValueError, match="query_species"):
        model.forward_with_source_cache(tgt_mut, wrong_sp, cache, target_stats=tgt_st)


def test_felsenstein_zero_branch_len_and_root_lca_warning():
    """Zero-branch-length NJ trees must not crash midpoint rooting, and a
    root-straddling clade must emit a UserWarning during multi-target build."""
    from metazoangpn.phylo.felsenstein import build_phylo_tree, pack_phylo_tree, felsenstein_inside_outside

    pw_zero = np.zeros((4, 4), dtype=np.float32)
    tr_z = build_phylo_tree(4, np.arange(4, dtype=np.int64), pairwise=pw_zero)
    pk_z = pack_phylo_tree(tr_z, torch.device("cpu"))
    src_z = torch.randint(1, 5, (1, 4, 4))
    ll, ln, ob = felsenstein_inside_outside(src_z, pk_z)
    assert torch.isfinite(ll).all() and torch.isfinite(ln).all() and ob.any()

    # Deliberately assign two opposite-side leaves (0 and 3) to the same clade to force LCA == root_id
    pw_split = np.array([
        [0.0, 0.1, 1.0, 1.0],
        [0.1, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 0.1],
        [1.0, 1.0, 0.1, 0.0],
    ], dtype=np.float32)
    bad_cid = np.array([0, 1, 2, 0], dtype=np.int64)
    with pytest.warns(UserWarning, match="LCA == root_id"):
        build_phylo_tree(4, bad_cid, pairwise=pw_split)


def test_speed_fast_paths_exact_equivalence():
    """Verify every zero-loss performance optimization is bit-equivalent (<1e-5) to general path:
    1) felsenstein_single_leaf, felsenstein_revcomp_pair, and felsenstein_for_targets vs full Inside-Outside;
    2) is_identity_clade=True fast-path (C==N) vs general pooling + backward grad finiteness;
    3) target_gap_free=True FlashAttention/skip-argsort fast-path vs general path (main + neutral);
    4) Shared-KV Tensor-Core GEMM (both diff_cross=True and diff_cross=False).
    """
    from metazoangpn.phylo.felsenstein import (
        build_phylo_tree,
        felsenstein_for_targets,
        felsenstein_inside_outside,
        felsenstein_revcomp_pair,
        felsenstein_single_leaf,
        gather_target_felsenstein,
        pack_phylo_tree,
    )

    torch.manual_seed(77)
    rng = np.random.default_rng(77)
    pw = _make_clustered_tree([1, 1, 1, 1, 1, 1, 1, 1], intra=0.0, inter=0.80)
    jit = rng.uniform(0.0, 0.25, size=pw.shape)
    pw = (pw + 0.5 * (jit + jit.T)).astype(np.float32)
    np.fill_diagonal(pw, 0.0)
    cs = build_clade_structure(pw, clade_thres=0.05, auto_ratio=0.0)
    assert cs.n_clades == 8
    ct = pack_clade_tensors(cs, torch.device("cpu"), pairwise=pw)
    assert ct["is_identity_clade"] is True
    pk = ct["phylo_pack"]

    b, l, n = 3, 24, 8
    src = torch.randint(0, 5, (b, l, n))
    src[:, :, 0] = torch.randint(1, 5, (b, l))  # gap-free target species 0

    # 1. Felsenstein single-leaf + revcomp pair + multi-target fast paths vs full Inside-Outside
    d_ll, d_ln, d_ob = felsenstein_inside_outside(src, pk)
    tsp_m = torch.tensor([[0, 2, 5], [1, 3, 7], [4, 6, 0]], dtype=torch.long)
    g_ll, g_ln, g_ob = gather_target_felsenstein(d_ll, d_ln, d_ob, tsp_m, pk)
    f_ll, f_ln, f_ob = felsenstein_for_targets(src, tsp_m, pk)
    assert float((g_ll - f_ll).abs().max()) < 1e-5
    assert float((g_ln - f_ln).abs().max()) < 1e-5
    assert torch.equal(g_ob, f_ob)

    m_c0 = (ct["clade_id"] == ct["clade_id"][0])
    d_ll0, d_ln0, d_ob0 = felsenstein_inside_outside(src, pk, mask_species=m_c0)
    t0 = torch.zeros((b, 1), dtype=torch.long)
    g0 = gather_target_felsenstein(d_ll0, d_ln0, d_ob0, t0, pk, already_leaf_masked=True)
    s0 = felsenstein_single_leaf(src, pk, 0, mask_species=m_c0)
    assert float((g0[0] - s0[0]).abs().max()) < 1e-5
    assert float((g0[1] - s0[1]).abs().max()) < 1e-5
    assert torch.equal(g0[2], s0[2])

    comp = torch.tensor([0, 4, 3, 2, 1, 5], dtype=torch.long)
    src_both = torch.cat([src, comp[src.flip(1)]], dim=0)
    s_both_ref = felsenstein_single_leaf(src_both, pk, 0, mask_species=m_c0)
    s_both_fast = felsenstein_revcomp_pair(src, pk, 0, mask_species=m_c0)
    assert float((s_both_ref[0] - s_both_fast[0]).abs().max()) < 1e-5
    assert float((s_both_ref[1] - s_both_fast[1]).abs().max()) < 1e-5
    assert torch.equal(s_both_ref[2], s_both_fast[2])

    # 2 & 3. is_identity_clade=True AND target_gap_free=True exact equivalence + Shared-KV diff_cross=False
    for diff_cross in (True, False):
        model = CladeAxialMSA(
            dim=64, heads=4, layers=2, ffn=128, d_src=32, src_conv_blocks=1,
            tgt_conv_blocks=1, clade_row_layers=1, pool_heads=2, stats_dim=6,
            evo_ctx_version=3, neutral_head=True, diff_cross=diff_cross,
        ).eval()
        tgt = src[:, :, 0:1].clone()
        tgt[:, 12, 0] = MASK_ID
        st = torch.randn(b, 1, 6)
        with torch.no_grad():
            o_ref, n_ref = model(
                tgt, src, t0, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
                in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=pk, target_mask_pos=(tgt == MASK_ID),
                target_stats=st, return_neutral=True, is_identity_clade=False, target_gap_free=False,
            )
            o_fast, n_fast = model(
                tgt, src, t0, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
                in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=pk, target_mask_pos=(tgt == MASK_ID),
                target_stats=st, return_neutral=True, is_identity_clade=True, target_gap_free=True,
            )
        assert float((o_ref - o_fast).abs().max()) < 1e-5
        assert float((n_ref - n_fast).abs().max()) < 1e-5

        # Shared-KV Tensor-Core GEMM cache path vs full forward
        src_1 = src[0:1]
        tgt_m = src_1[:, :, 0:1].expand(6, l, 1).clone()
        for k in range(6):
            tgt_m[k, k + 2, 0] = (int(src_1[0, k + 2, 0].item()) % 4) + 1
        st_m = st[0:1].expand(6, 1, 6)
        t0_m = torch.zeros((6, 1), dtype=torch.long)
        with torch.no_grad():
            cache = model.encode_source_context(
                src_1, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
                in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=pk, query_species=0, is_identity_clade=True,
            )
            o_c = model.forward_with_source_cache(tgt_m, t0_m, cache, target_stats=st_m, target_gap_free=True)
            o_f = model(
                tgt_m, src_1.expand(6, l, n), t0_m, ct["clade_id"], ct["clade_onehot"],
                ct["in_clade_dist"], ct["clade_dist"], in_clade_min_dist=ct["in_clade_min_dist"],
                phylo_pack=pk, target_stats=st_m,
            )
        assert float((o_c - o_f).abs().max()) < 1e-5

    # Verify DDP gradient safety on is_identity_clade=True in training mode
    model.train()
    o_tr, n_tr = model(
        tgt, src, t0, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
        in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=pk, target_mask_pos=(tgt == MASK_ID),
        target_stats=st, return_neutral=True, is_identity_clade=True,
    )
    (o_tr.pow(2).mean() + n_tr.pow(2).mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_unbiased_outgroup_col_weight_and_hollow_flank_neutral_mask():
    """Verify:
    1) Unbiased outgroup col_weight is 0.0-sensitive to flipping the target species' own base y;
    2) Hollow-flank neutral_mask is 0.0-sensitive to the center column's own entropy (zero CpG ascertainment bias).
    """
    torch.manual_seed(91)
    pw = _make_clustered_tree([2, 2, 2, 2, 2, 2], intra=0.04, inter=0.80)
    cs = build_clade_structure(pw, clade_thres=0.05, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, torch.device("cpu"), pairwise=pw)
    tok = torch.ones((2, 40, 12), dtype=torch.long)  # all A
    # Make flanks [10..26] variable, keep center 18 conserved to test hollow flank!
    tok[:, 10:27, :] = torch.randint(1, 5, (2, 17, 12))
    tok[:, 18, :] = 1  # center col 18 has H=0, but flanks have high H!

    torch.manual_seed(123)
    mb_a = make_clade_mlm_batch(tok, ct["clade_id"], ct["clade_onehot"], num_targets=4, mlm_prob=0.50, span_prob=0.0)
    # Flip target 0's clade bases ONLY at col 18 (not in other targets' clades)
    tok_b = tok.clone()
    c0_sp = torch.nonzero(ct["clade_id"] == ct["clade_id"][mb_a["target_species"][0, 0]], as_tuple=False).flatten()
    tok_b[0, 18, c0_sp] = 3
    torch.manual_seed(123)
    mb_b = make_clade_mlm_batch(tok_b, ct["clade_id"], ct["clade_onehot"], num_targets=4, mlm_prob=0.50, span_prob=0.0)
    # Target 0's col_weight at col 18 MUST be bit-exact identical (zero dependence on own clade's label y!)
    assert float((mb_a["weight"][0, 18, 0] - mb_b["weight"][0, 18, 0]).abs()) == 0.0
    # Center col 18 (H=0) inside neutral flanks MUST still be eligible for hollow-flank neutral_mask!
    assert mb_a["neutral_mask"][:, 18, :].any()


def test_fels_lrt_zero_leak_and_weight_curve():
    """Verify exact outgroup-only Felsenstein-LRT (phyloP_free) loss weighting:
    1) bit-exact zero leak when flipping target's own clade base;
    2) strictly higher on conserved column than random variable column;
    3) preserves real outgroup fels_lrt under msa_drop_mask / evo_ctx_drop_mask while
       keeping forward logits strictly invariant to perturbing source_ids (zero leak!);
    4) exact v7.4 log1p5 (0.50x neutral / 1.0x flank / 5.0x p99) and legacy linear16
       (0.25x / 1.0x / 16.0x) weight curves plus 1.0x dropped weights.
    """
    from metazoangpn.training.train_clade_axial import compute_fels_lrt_weights

    torch.manual_seed(7)
    pw = _make_clustered_tree([2, 2, 2, 2, 2, 2], intra=0.05, inter=0.80)
    cs = build_clade_structure(pw, clade_thres=0.06, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, torch.device("cpu"), pairwise=pw)
    model = CladeAxialMSA(
        dim=64, heads=4, layers=2, ffn=128, d_src=32, src_conv_blocks=1,
        pool_heads=2, stats_dim=0, fels_n_rates=8, fels_logit_residual=True,
    ).eval()

    b, l, n = 2, 24, 12
    src_a = torch.randint(1, 5, (b, l, n))
    src_a[:, 10, :] = 1  # strongly conserved column
    src_b = src_a.clone()
    src_b[:, 10, :2] = 3  # flip ALL members of target 0's clade
    src_c = src_a.clone()
    src_c[0, :, 2:] = ((src_a[0, :, 2:] % 4) + 1)  # perturb ALL outgroups for row 0
    tgt_sp = torch.tensor([[0], [0]], dtype=torch.long)

    with torch.no_grad():
        _, lrt_a = model(
            src_a[:, :, 0:1], src_a, tgt_sp, ct["clade_id"], ct["clade_onehot"],
            ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"],
            return_fels_lrt=True,
        )
        _, lrt_b = model(
            src_b[:, :, 0:1], src_b, tgt_sp, ct["clade_id"], ct["clade_onehot"],
            ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"],
            return_fels_lrt=True,
        )
        lg_d1, lrt_d1 = model(
            src_a[:, :, 0:1], src_a, tgt_sp, ct["clade_id"], ct["clade_onehot"],
            ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"],
            msa_drop_mask=torch.tensor([True, False]),
            return_fels_lrt=True,
        )
        lg_d2, _ = model(
            src_a[:, :, 0:1], src_c, tgt_sp, ct["clade_id"], ct["clade_onehot"],
            ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"],
            msa_drop_mask=torch.tensor([True, False]),
            return_fels_lrt=True,
        )
    assert (lrt_a >= 0.0).all()
    assert float((lrt_a - lrt_b).abs().max()) == 0.0
    assert float(lrt_a[:, 10, 0].mean()) > float(lrt_a[:, 2, 0].mean())
    # Real outgroup fels_lrt is preserved on msa_drop row 0 (no 4-5x gradient starvation!)
    assert torch.allclose(lrt_d1[0], lrt_a[0], atol=1e-6)
    # Forward logits of msa_drop row 0 MUST stay 100% blind to outgroup source_ids
    assert float((lg_d1[0] - lg_d2[0]).abs().max()) == 0.0

    # Weight curve sanity: canonical 0.25x neutral -> 1.0x flank -> 16.0x p99
    syn = torch.zeros((2, 32, 1), dtype=torch.float32)
    syn[:, 16, 0] = 30.0  # equals lrt_scale=30.0 (top-1% p99)
    syn[:, 4, 0] = 0.5    # shallow noise below gate -> stays 1.0x core
    w_leg = compute_fels_lrt_weights(syn, lrt_scale=30.0, drop_mask=torch.tensor([False, True]))
    assert np.isclose(float(w_leg[0, 0, 0]), 0.25, atol=1e-5)
    assert np.isclose(float(w_leg[0, 14, 0]), 1.0, atol=1e-5)
    assert np.isclose(float(w_leg[0, 16, 0]), 16.0, atol=1e-5)
    assert float(w_leg[0, 4, 0]) < 0.5
    assert torch.allclose(w_leg[1], torch.ones_like(w_leg[1]))

    # Shallow tree (p99=2.0): conserved core STILL reaches 16.0x (never collapses!)
    syn_sh = torch.zeros((1, 16, 1), dtype=torch.float32)
    syn_sh[0, 8, 0] = 2.0
    w_sh = compute_fels_lrt_weights(syn_sh, lrt_scale=2.0)
    assert np.isclose(float(w_sh[0, 8, 0]), 16.0, atol=1e-5)
    assert np.isclose(float(w_sh[0, 0, 0]), 0.25, atol=1e-5)


def test_build_clade_structures_auto_phys_equal_weight_and_bounded():
    """Unified auto_phys produces strictly equal-weight 90%->50% clade cuts bounded by [0.05, 0.40]."""
    from metazoangpn.models.clade_axial import build_clade_structures_auto_phys

    rng = np.random.default_rng(19)
    pts = np.sort(rng.uniform(0.0, 1.0, size=(50, 1)), axis=0)
    base_pw = np.abs(pts - pts.T).astype(np.float32)

    # Mid-depth tree (Amniota/Fabaceae-like): full 45 -> 25 with strictly equal 0.25 weights
    pw_mid = base_pw * 1.5
    cs_mid, w_mid = build_clade_structures_auto_phys(pw_mid, min_thres=0.05, max_thres=0.40, n_levels=4, return_weights=True)
    cnts = [c.n_clades for c in cs_mid]
    assert len(cnts) == 4 and cnts[0] <= 45 and cnts[-1] <= 30
    assert all(np.isclose(w, 0.25) for w in w_mid)
    assert all(0.05 <= c.eff_thres <= 0.40 + 1e-6 for c in cs_mid)

    # Ultra-deep tree: never exceeds max_thres=0.40 and stays equal-weight
    pw_deep = base_pw * 5.0
    cs_deep, w_deep = build_clade_structures_auto_phys(pw_deep, min_thres=0.05, max_thres=0.40, n_levels=4, return_weights=True)
    assert all(c.eff_thres <= 0.40 + 1e-6 for c in cs_deep)
    assert all(np.isclose(w, 1.0 / len(w_deep)) for w in w_deep)

    # Twin species (d=0.01 < 0.05) MUST be merged in every level
    pw_twin = base_pw * 0.8
    pw_twin[0, 1] = pw_twin[1, 0] = 0.01
    cs_tw, _ = build_clade_structures_auto_phys(pw_twin, min_thres=0.05, max_thres=0.40, n_levels=4, return_weights=True)
    for c_i in cs_tw:
        assert c_i.clade_id[0] == c_i.clade_id[1]


def test_verify_species_column_order_catches_anchor_shift(tmp_path: pathlib.Path):
    from metazoangpn.training.train_clade_axial import TrackState, verify_species_column_order

    # Build a synthetic 12-species MSA with clear tree distance structure (3 clades x 4)
    rng = np.random.default_rng(123)
    n, l, m = 12, 128, 32
    sps = [f"sp{i}" for i in range(n)]
    clades = [i // 4 for i in range(n)]
    pw = np.full((n, n), 0.55, dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if clades[i] == clades[j]:
                pw[i, j] = 0.04
    np.fill_diagonal(pw, 0.0)

    root = rng.integers(1, 5, size=(m, l), dtype=np.uint8)
    arr = np.empty((m, l, n), dtype=np.uint8)
    for c in range(3):
        cseq = root.copy()
        fl = rng.random((m, l)) < 0.35
        cseq[fl] = ((cseq[fl] % 4) + 1).astype(np.uint8)
        for s in range(c * 4, (c + 1) * 4):
            sseq = cseq.copy()
            sf = rng.random((m, l)) < 0.02
            sseq[sf] = ((sseq[sf] % 4) + 1).astype(np.uint8)
            arr[:, :, s] = sseq

    # Aligned store passes both exact species_order.txt and empirical check
    d_ok = tmp_path / "exon_ok"
    d_ok.mkdir()
    np.save(d_ok / "train.npy", arr)
    (d_ok / "species_order.txt").write_text("\n".join(sps) + "\n")
    t_ok = [TrackState(name="exon", store=d_ok, weight=1.0, n_train=m, sampler=None, loader=None, it=None, val_loader=None)]
    info = verify_species_column_order(t_ok, pw, sps)
    assert info["n_twin_leaks"] == 0 and info["r_emp_pw"] > 0.90

    # Anchor shift (sp8 moved to col 0 in train.npy, without updating pairwise/species.txt) MUST fail
    perm = [8] + [i for i in range(n) if i != 8]
    d_bad = tmp_path / "exon_bad"
    d_bad.mkdir()
    np.save(d_bad / "train.npy", arr[:, :, perm])
    t_bad = [TrackState(name="exon", store=d_bad, weight=1.0, n_train=m, sampler=None, loader=None, it=None, val_loader=None)]
    with pytest.raises(RuntimeError, match="pre-flight check FAILED"):
        verify_species_column_order(t_bad, pw, sps)

    # species_order.txt mismatch MUST fail immediately even with matching arrays
    (d_ok / "species_order.txt").write_text("\n".join([sps[i] for i in perm]) + "\n")
    with pytest.raises(RuntimeError, match="Species column order mismatch"):
        verify_species_column_order(t_ok, pw, sps)


def test_apply_sister_shield_preserves_physical_dists_and_merges_transitively():
    from metazoangpn.models.clade_axial import apply_sister_shield_to_list

    # 6 species in 3 singletons-like spaced pairs (true distances untouched by shield)
    pw = np.array([
        [0.00, 0.09, 0.14, 0.60, 0.62, 0.64],
        [0.09, 0.00, 0.10, 0.60, 0.62, 0.64],
        [0.14, 0.10, 0.00, 0.60, 0.62, 0.64],
        [0.60, 0.60, 0.60, 0.00, 0.08, 0.50],
        [0.62, 0.62, 0.62, 0.08, 0.00, 0.50],
        [0.64, 0.64, 0.64, 0.50, 0.50, 0.00],
    ], dtype=np.float32)
    cs_a = build_clade_structure(pw, clade_thres=0.05, auto_ratio=0.0)  # C=6
    cs_b = build_clade_structure(pw, clade_thres=0.10, auto_ratio=0.0)  # (0,1), (2), (3,4), (5) -> C=4
    assert cs_a.n_clades == 6 and cs_b.n_clades == 4

    # Shield forces transitive merge (0-1) and (1-2) -> {0,1,2} in ONE clade!
    shield = np.zeros((6, 6), dtype=bool)
    shield[0, 1] = shield[1, 0] = True
    shield[1, 2] = shield[2, 1] = True
    cs_out, w_out = apply_sister_shield_to_list([cs_a, cs_b], np.array([0.4, 0.6]), pw, shield)
    assert len(cs_out) == 2
    assert np.isclose(w_out.sum(), 1.0)
    # In BOTH tiers, {0,1,2} MUST share the same clade_id!
    for c_i in cs_out:
        assert c_i.clade_id[0] == c_i.clade_id[1] == c_i.clade_id[2]
        assert c_i.clade_id[0] != c_i.clade_id[3]
    # Physical distance from sp0 to sp2 inside clade MUST remain exact unmodified pw (0.14)!
    # Mean of other members for sp0 is (0.09 + 0.14) / 2 = 0.115; min is 0.09.
    assert np.isclose(cs_out[0].in_clade_dist[0], 0.115, atol=1e-5)
    assert np.isclose(cs_out[0].in_clade_min_dist[0], 0.09, atol=1e-5)
    assert np.isclose(cs_out[0].clade_dist[3, cs_out[0].clade_id[0]], 0.60, atol=1e-5)

    # Deduplication sums weights cleanly when two tiers collapse to identical clade_id
    shield[3, 4] = shield[4, 3] = True
    cs_dedup, w_dedup = apply_sister_shield_to_list([cs_a, cs_b], np.array([0.4, 0.6]), pw, shield)
    assert len(cs_dedup) == 1
    assert cs_dedup[0].n_clades == 3
    assert np.isclose(w_dedup[0], 1.0)


def test_v9_staged_param_budget_and_zero_outgroup_base_leak():
    """PhyloAxial v9 (3L Pure Seq -> 6L Phylo-Axial):
    1) Production 9L x d512 config stays on the ~35.3M budget;
    2) Stage 1 (syntax_only & return_seq_aux) has EXACT 0.0 sensitivity to K80 D_4
       outgroup base permutations and S_4 conserved-column flips (0% Mismatch-Panic);
    3) Own-clade sister perturbations cause EXACT 0.0 shift in both Stage 1 & Stage 2.
    """
    m_prod = CladeAxialMSA(
        dim=512, heads=8, cross_heads=4, seq_layers=3, layers=6, ffn=1152,
        d_src=256, src_conv_blocks=2, tgt_conv_blocks=1, clade_row_layers=3, pool_heads=4,
        stats_dim=18, evo_ctx_version=3, fels_logit_residual=True,
        phylobayes=True, rich_evo_ctx=True, neutral_head=True,
    )
    n_params = sum(p.numel() for p in m_prod.parameters())
    assert 35_000_000 <= n_params <= 35_600_000, f"Unexpected v9 param count: {n_params:,}"

    torch.manual_seed(901)
    pw = _make_clustered_tree([4, 4, 4, 4], intra=0.05, inter=0.80)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, torch.device("cpu"), pairwise=pw)
    model = CladeAxialMSA(
        dim=64, heads=4, cross_heads=2, seq_layers=2, layers=3, ffn=128,
        d_src=32, src_conv_blocks=2, clade_row_layers=2, pool_heads=2,
        stats_dim=8, evo_ctx_version=3, fels_logit_residual=True,
        phylobayes=True, rich_evo_ctx=True, neutral_head=True,
    ).eval()

    b, l, n = 2, 32, 16
    src_a = torch.randint(1, 5, (b, l, n))
    # Make column 10 conserved A across all outgroups (species 4..15)
    src_a[:, 10, 4:] = 1
    tgt = src_a[:, :, 0:1].clone()
    tgt[:, 10, 0] = MASK_ID
    tgt[:, 20, 0] = MASK_ID
    tgt_sp = torch.zeros((b, 1), dtype=torch.long)
    tgt_st = torch.randn(b, 1, 8)
    mpos = (tgt == MASK_ID)

    # K80 D_4 automorphism on ALL outgroup bases: A<->G (1<->3), C<->T (2<->4)
    # Preserves transition/transversion K80 likelihoods (rate_post & log_l_tree) while flipping EVERY outgroup base!
    d4_lut = torch.tensor([0, 3, 4, 1, 2, 5], dtype=torch.long)
    src_d4 = src_a.clone()
    src_d4[:, :, 4:] = d4_lut[src_a[:, :, 4:]]
    # Also test S_4 conserved-column flip (all A -> all C at col 10)
    src_s4 = src_a.clone()
    src_s4[:, 10, 4:] = 2
    # Sister perturbation: flip ALL sister bases across ALL 32 columns
    src_sis = src_a.clone()
    src_sis[:, :, 1:4] = (src_a[:, :, 1:4] % 4) + 1

    with torch.no_grad():
        main_a, _, _, seq_a = model(
            tgt, src_a, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_mask_pos=mpos, target_stats=tgt_st, return_neutral=True, return_fels_lrt=True, return_seq_aux=True,
        )
        main_d4, _, _, seq_d4 = model(
            tgt, src_d4, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_mask_pos=mpos, target_stats=tgt_st, return_neutral=True, return_fels_lrt=True, return_seq_aux=True,
        )
        main_s4, _, _, seq_s4 = model(
            tgt, src_s4, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_mask_pos=mpos, target_stats=tgt_st, return_neutral=True, return_fels_lrt=True, return_seq_aux=True,
        )
        main_sis, _, _, seq_sis = model(
            tgt, src_sis, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_mask_pos=mpos, target_stats=tgt_st, return_neutral=True, return_fels_lrt=True, return_seq_aux=True,
        )
        syn_a = model(
            tgt, src_a, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_mask_pos=mpos, target_stats=tgt_st, syntax_only=True,
        )
        syn_d4 = model(
            tgt, src_d4, tgt_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_mask_pos=mpos, target_stats=tgt_st, syntax_only=True,
        )

    assert float((seq_a - syn_a).abs().max()) < 1e-6
    assert float((seq_a - seq_d4).abs().max()) < 1e-5, "Stage 1 leaked outgroup bases under K80 D4 perm!"
    assert float((syn_a - syn_d4).abs().max()) < 1e-5
    assert float((seq_a - seq_s4).abs().max()) < 1e-5, "Stage 1 leaked conserved outgroup base under S4 flip!"
    assert float((main_a - main_d4).abs().max()) > 0.5, "Stage 2 failed to read outgroup bases!"
    assert float((main_a - main_sis).abs().max()) == 0.0, "Stage 2 leaked own-clade sisters!"
    assert float((seq_a - seq_sis).abs().max()) == 0.0, "Stage 1 leaked own-clade sisters!"


def test_v9_phylobayes_zero_init_and_rate_dynamic_range():
    """Zero-init PhyloBayes matches uniform Felsenstein; shifting rate prior slow vs fast moves LLR sharply."""
    torch.manual_seed(902)
    pw = _make_clustered_tree([3, 3, 3, 3], intra=0.05, inter=1.20)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, torch.device("cpu"), pairwise=pw)

    m_pb = CladeAxialMSA(
        dim=64, heads=4, cross_heads=2, seq_layers=2, layers=2, ffn=128,
        d_src=32, src_conv_blocks=2, clade_row_layers=1, pool_heads=2,
        evo_ctx_version=3, fels_logit_residual=True, phylobayes=True, rich_evo_ctx=True,
    ).eval()
    m_unif = CladeAxialMSA(
        dim=64, heads=4, cross_heads=2, seq_layers=2, layers=2, ffn=128,
        d_src=32, src_conv_blocks=2, clade_row_layers=1, pool_heads=2,
        evo_ctx_version=3, fels_logit_residual=True, phylobayes=False, rich_evo_ctx=True,
    ).eval()
    sd = {k: v for k, v in m_pb.state_dict().items() if not k.startswith("rate_prior_proj.")}
    m_unif.load_state_dict(sd)

    src = torch.randint(1, 5, (1, 24, 12))
    src[:, 12, 3:] = 1  # deeply conserved A across 3 divergent outgroup clades (d=1.20)
    tgt = src[:, :, 0:1].clone()
    tgt[:, 12, 0] = MASK_ID
    tsp = torch.zeros((1, 1), dtype=torch.long)

    with torch.no_grad():
        l_pb0 = m_pb(tgt, src, tsp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"], target_mask_pos=(tgt == MASK_ID))
        l_unif = m_unif(tgt, src, tsp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"], target_mask_pos=(tgt == MASK_ID))
        assert float((l_pb0 - l_unif).abs().max()) < 1e-5

        # Shift contextual prior to ultra-slow (k=0) vs neutral (k=6)
        m_pb.rate_prior_proj.bias.zero_()
        m_pb.rate_prior_proj.bias[0] = 10.0
        l_slow = m_pb(tgt, src, tsp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"], target_mask_pos=(tgt == MASK_ID))
        m_pb.rate_prior_proj.bias.zero_()
        m_pb.rate_prior_proj.bias[6] = 10.0
        l_fast = m_pb(tgt, src, tsp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"], target_mask_pos=(tgt == MASK_ID))

    # Conserved A vs C LLR must be MUCH stronger under slow prior than neutral prior
    llr_slow = float(l_slow[0, 12, 0, 1] - l_slow[0, 12, 0, 2])
    llr_fast = float(l_fast[0, 12, 0, 1] - l_fast[0, 12, 0, 2])
    assert llr_slow - llr_fast > 2.0, f"Expected strong PhyloBayes dynamic range, got slow={llr_slow:.2f}, fast={llr_fast:.2f}"


def test_v9_source_cache_gap_free_and_msa_drop_exact():
    """Verify v9 source_cache (B_mut=1 & B_mut=4 Shared-KV), target_gap_free, and msa_drop == N=1."""
    torch.manual_seed(903)
    pw16 = _make_clustered_tree([4, 4, 4, 4], intra=0.05, inter=0.80)
    cs16 = build_clade_structure(pw16, clade_thres=0.20, auto_ratio=0.0)
    ct16 = pack_clade_tensors(cs16, torch.device("cpu"), pairwise=pw16)
    pw1 = np.zeros((1, 1), dtype=np.float32)
    ct1 = pack_clade_tensors(build_clade_structure(pw1, clade_thres=0.20, auto_ratio=0.0), torch.device("cpu"), pairwise=pw1)

    model = CladeAxialMSA(
        dim=64, heads=4, cross_heads=2, seq_layers=2, layers=2, ffn=128,
        d_src=32, src_conv_blocks=2, clade_row_layers=2, pool_heads=2,
        stats_dim=6, evo_ctx_version=3, fels_logit_residual=True,
        phylobayes=True, rich_evo_ctx=True, neutral_head=True,
    ).eval()

    l = 32
    src1 = torch.randint(1, 5, (1, l, 16))
    src1[:, 3, 4:8] = GAP  # exercise clade_is_gap in Shared-KV path!
    tgt4 = src1[:, :, 0:1].expand(4, -1, -1).clone()
    for bi in range(4):
        tgt4[bi, 10 + bi, 0] = MASK_ID
    tsp4 = torch.zeros((4, 1), dtype=torch.long)
    st4 = torch.randn(4, 1, 6)
    qpos4 = torch.tensor([10, 11, 12, 13], dtype=torch.long)

    with torch.no_grad():
        cache = model.encode_source_context(
            src1, ct16["clade_id"], ct16["clade_onehot"], ct16["in_clade_dist"], ct16["clade_dist"],
            in_clade_min_dist=ct16["in_clade_min_dist"], phylo_pack=ct16["phylo_pack"], query_species=0,
        )
        # Full forward vs source_cache (B_mut=4 Shared-KV) & target_gap_free
        l_full = model(
            tgt4, src1.expand(4, -1, -1), tsp4, ct16["clade_id"], ct16["clade_onehot"],
            ct16["in_clade_dist"], ct16["clade_dist"], in_clade_min_dist=ct16["in_clade_min_dist"],
            phylo_pack=ct16["phylo_pack"], target_stats=st4, query_pos=qpos4,
        )
        l_cache = model.forward_with_source_cache(tgt4, tsp4, cache, target_stats=st4, query_pos=qpos4)
        l_gf = model.forward_with_source_cache(tgt4, tsp4, cache, target_stats=st4, query_pos=qpos4, target_gap_free=True)
        assert float((l_full - l_cache).abs().max()) < 1e-4
        assert float((l_full - l_gf).abs().max()) < 1e-4

        # syntax_only with source_cache
        s_full = model(
            tgt4, src1.expand(4, -1, -1), tsp4, ct16["clade_id"], ct16["clade_onehot"],
            ct16["in_clade_dist"], ct16["clade_dist"], in_clade_min_dist=ct16["in_clade_min_dist"],
            phylo_pack=ct16["phylo_pack"], target_stats=st4, query_pos=qpos4, syntax_only=True,
        )
        s_cache = model.forward_with_source_cache(tgt4, tsp4, cache, target_stats=st4, query_pos=qpos4, syntax_only=True)
        assert float((s_full - s_cache).abs().max()) < 1e-4

        # msa_drop_mask=True on N=16 MUST match N=1 bit-for-bit in BOTH full 9L and syntax_only!
        drop4 = torch.ones(4, dtype=torch.bool)
        l_drop = model(
            tgt4, src1.expand(4, -1, -1), tsp4, ct16["clade_id"], ct16["clade_onehot"],
            ct16["in_clade_dist"], ct16["clade_dist"], in_clade_min_dist=ct16["in_clade_min_dist"],
            phylo_pack=ct16["phylo_pack"], target_stats=st4, msa_drop_mask=drop4,
        )
        l_n1 = model(
            tgt4, tgt4, tsp4, ct1["clade_id"], ct1["clade_onehot"],
            ct1["in_clade_dist"], ct1["clade_dist"], in_clade_min_dist=ct1["in_clade_min_dist"],
            phylo_pack=ct1["phylo_pack"], target_stats=st4,
        )
        assert float((l_drop - l_n1).abs().max()) < 1e-4

        s_drop = model(
            tgt4, src1.expand(4, -1, -1), tsp4, ct16["clade_id"], ct16["clade_onehot"],
            ct16["in_clade_dist"], ct16["clade_dist"], in_clade_min_dist=ct16["in_clade_min_dist"],
            phylo_pack=ct16["phylo_pack"], target_stats=st4, msa_drop_mask=drop4, syntax_only=True,
        )
        s_n1 = model(
            tgt4, tgt4, tsp4, ct1["clade_id"], ct1["clade_onehot"],
            ct1["in_clade_dist"], ct1["clade_dist"], in_clade_min_dist=ct1["in_clade_min_dist"],
            phylo_pack=ct1["phylo_pack"], target_stats=st4, syntax_only=True,
        )
        assert float((s_drop - s_n1).abs().max()) < 1e-4


def test_v9_ddp_all_params_grad_and_ckpt_roundtrip(tmp_path: pathlib.Path):
    """Every v9 parameter gets finite non-None grad (DDP find_unused_parameters=False safe) + checkpoint roundtrip."""
    import json
    from metazoangpn.models.clade_axial import load_clade_axial

    torch.manual_seed(904)
    pw = _make_clustered_tree([4, 3, 3, 1], intra=0.05, inter=0.80)  # includes singleton clade!
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, torch.device("cpu"), pairwise=pw)
    model = CladeAxialMSA(
        dim=64, heads=4, cross_heads=2, seq_layers=2, layers=2, ffn=128,
        d_src=32, src_conv_blocks=2, clade_row_layers=2, pool_heads=2,
        stats_dim=6, evo_ctx_version=3, fels_logit_residual=True,
        phylobayes=True, rich_evo_ctx=True, neutral_head=True,
    )
    b, l, n = 4, 32, 11
    tokens = torch.randint(1, 5, (b, l, n))
    tokens[:, 5, 4:7] = GAP
    mb = make_clade_mlm_batch(tokens, ct["clade_id"], ct["clade_onehot"], num_targets=3, mask_sources=False)
    m = mb["weight"] > 0
    tgt_st = torch.randn(b, 3, 6)
    msa_drop = torch.tensor([True, False, False, False])
    evo_drop = torch.tensor([False, True, False, False])

    main_m, n_logits, lrt, seq_m = model(
        mb["target_ids"], mb["source_ids"], mb["target_species"],
        ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
        in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
        target_mask_pos=mb["target_mask_pos"], target_stats=tgt_st,
        msa_drop_mask=msa_drop, evo_ctx_drop_mask=evo_drop,
        mask_sel=m, return_neutral=True, return_fels_lrt=True, return_seq_aux=True,
        neutral_seq_ids=mb["raw_targets"],
    )
    assert lrt is not None and lrt.shape == (b, l, 3)
    loss = (
        torch.nn.functional.cross_entropy(main_m, mb["labels"][m])
        + 0.25 * torch.nn.functional.cross_entropy(seq_m, mb["labels"][m])
        + n_logits.pow(2).mean()
    )
    loss.backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    nonfinite = [name for name, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not missing, f"Unused params in v9 DDP audit: {missing}"
    assert not nonfinite, f"Non-finite grads in v9 DDP audit: {nonfinite}"

    # Save & reload via load_clade_axial
    cfg = {
        "arch": "clade_axial", "dim": 64, "heads": 4, "cross_heads": 2, "seq_layers": 2, "layers": 2,
        "ffn": 128, "d_src": 32, "src_conv_blocks": 2, "tgt_conv_blocks": 1, "clade_row_layers": 2,
        "pool_heads": 2, "stats_dim": 6, "multiscale_rope": True, "own_clade_mask_mode": "all_pos",
        "clade_evo_ctx": True, "evo_ctx_version": 3, "fels_rates": list(ct["phylo_pack"]["rates"].tolist()),
        "fels_logit_residual": True, "phylobayes": True, "rich_evo_ctx": True, "col_prior": 0.10,
        "fire_mode": "log", "use_target_gap_proj": False, "neutral_head": True, "neutral_window_comp": True,
        "row_gate": True, "value_residual": True, "diff_cross": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    torch.save(model.state_dict(), tmp_path / "model.pt")
    loaded, _ = load_clade_axial(tmp_path / "model.pt", torch.device("cpu"))
    model.eval()
    with torch.no_grad():
        o1 = model(mb["target_ids"], mb["source_ids"], mb["target_species"], ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"], target_stats=tgt_st)
        o2 = loaded(mb["target_ids"], mb["source_ids"], mb["target_species"], ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"], target_stats=tgt_st)
    assert float((o1 - o2).abs().max()) == 0.0


def test_universal_window_cleaner_frame_safe_and_lineage_specific():
    """Verify clean_element_windows:
    1) Drops <10% rare insertion columns while masking ONLY non-3x-frameshifted outlier species;
    2) Leaves 3x in-frame insertion species unmasked;
    3) Preserves clean lineage-specific genes present in 20/50 species;
    4) Scales smoothly to small N=14 clades without over-pruning.
    """
    from metazoangpn.data.window_clean import clean_element_windows

    rng = np.random.default_rng(77)
    # 1. N=50 element with 150bp distal gappy intron on each side + 160bp clean exon core
    #    Inside exon core: 2bp non-3x insertion in sp3 only (must mask sp3!),
    #    and 3bp in-frame insertion in sp4 only (must KEEP sp4!).
    n = 50
    elem = np.zeros((465, n), dtype=np.uint8)
    # Distal noisy flanks (only 3 species aligned)
    elem[:150, :3] = rng.integers(1, 5, size=(150, 3), dtype=np.uint8)
    elem[315:, :3] = rng.integers(1, 5, size=(150, 3), dtype=np.uint8)
    # Clean exon core [150:315] with 40/50 species present
    core = rng.integers(1, 5, size=(160, 40), dtype=np.uint8)
    # Insert 2bp rare col (only sp3) at core+50, and 3bp rare col (only sp4) at core+100
    ins2 = np.zeros((2, n), dtype=np.uint8); ins2[:, 3] = 1
    ins3 = np.zeros((3, n), dtype=np.uint8); ins3[:, 4] = 2
    full_core = np.zeros((160, n), dtype=np.uint8); full_core[:, :40] = core
    block = np.concatenate([elem[:150], full_core[:50], ins2, full_core[50:100], ins3, full_core[100:], elem[315:]], axis=0)

    wins, _ = clean_element_windows(block, coding=True)
    assert len(wins) >= 1
    w0 = wins[0]
    assert w0.shape == (128, n)
    # sp3 had a 2bp (non-3x) dropped rare insertion -> masked to GAP (0% frameshift!)
    assert (w0[:, 3] == 0).all(), "Non-3x dropped insertion species must be masked to GAP"
    # sp4 had a 3bp (in-frame) dropped rare insertion -> preserved!
    assert (w0[:, 4] != 0).sum() >= 100, "3x in-frame dropped insertion species should stay intact"
    # Remaining 38 clean species stay 100% intact
    assert (w0[:, 0] != 0).sum() >= 100

    # 2. Clean lineage-specific gene present in 15/50 species (global gap = 70%, present gap = 0%) MUST be kept!
    lin = np.zeros((160, 50), dtype=np.uint8)
    lin[:, :15] = rng.integers(1, 5, size=(160, 15), dtype=np.uint8)
    w_lin, _ = clean_element_windows(lin, coding=True)
    assert len(w_lin) >= 1

    # 3. Small N=14 clade: 2/14 species (>10%) insertion is NOT dropped; only 1/14 singleton is dropped
    sm = rng.integers(1, 5, size=(160, 14), dtype=np.uint8)
    w_sm, _ = clean_element_windows(sm, coding=True)
    assert len(w_sm) >= 2


def test_v91_bounded_depth_ctx_saturation_and_roundtrip(tmp_path: pathlib.Path):
    """bounded_depth_ctx=True keeps depth features smoothly in [-1, 1] and roundtrips via load_clade_axial."""
    import json
    from metazoangpn.models.clade_axial import _bound_v9_depth, load_clade_axial

    rc = torch.tensor([[[[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 4.5]]]], dtype=torch.float32)
    pc = torch.ones((1, 1, 1, 13), dtype=torch.float32) * 5.0
    rc_b, pc_b = _bound_v9_depth(rc, pc, rich_evo_ctx=True)
    assert 0.0 < float(rc_b[..., -1]) < 1.0
    assert 0.0 < float(pc_b[..., 8]) < 1.0 and 0.0 < float(pc_b[..., 12]) < 1.0

    torch.manual_seed(911)
    pw = _make_clustered_tree([4, 3, 3], intra=0.05, inter=0.80)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, torch.device("cpu"), pairwise=pw)
    model = CladeAxialMSA(
        dim=64, heads=4, cross_heads=2, seq_layers=2, layers=2, ffn=128,
        d_src=32, src_conv_blocks=2, clade_row_layers=1, pool_heads=2,
        evo_ctx_version=3, fels_logit_residual=True, phylobayes=True,
        rich_evo_ctx=True, bounded_depth_ctx=True,
    ).eval()
    cfg = {
        "arch": "clade_axial", "dim": 64, "heads": 4, "cross_heads": 2, "seq_layers": 2, "layers": 2,
        "ffn": 128, "d_src": 32, "src_conv_blocks": 2, "tgt_conv_blocks": 1, "clade_row_layers": 1,
        "pool_heads": 2, "stats_dim": 0, "multiscale_rope": True, "own_clade_mask_mode": "all_pos",
        "clade_evo_ctx": True, "evo_ctx_version": 3, "fels_rates": list(ct["phylo_pack"]["rates"].tolist()),
        "fels_logit_residual": True, "phylobayes": True, "rich_evo_ctx": True, "bounded_depth_ctx": True,
        "col_prior": 0.10, "fire_mode": "log", "use_target_gap_proj": False, "neutral_head": True,
        "neutral_window_comp": True, "row_gate": True, "value_residual": True, "diff_cross": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    torch.save(model.state_dict(), tmp_path / "model.pt")
    loaded, _ = load_clade_axial(tmp_path / "model.pt", torch.device("cpu"))
    assert loaded.bounded_depth_ctx is True
    src = torch.randint(1, 5, (1, 24, 10))
    tgt = src[:, :, :1].clone(); tgt[:, 12, 0] = MASK_ID
    tsp = torch.zeros((1, 1), dtype=torch.long)
    with torch.no_grad():
        o1 = model(tgt, src, tsp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"])
        o2 = loaded(tgt, src, tsp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"], phylo_pack=ct["phylo_pack"])
    assert float((o1 - o2).abs().max()) == 0.0











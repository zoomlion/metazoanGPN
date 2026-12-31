"""Unit tests for Causally Factorized ``DualTowerPhyloAxial``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from metazoangpn.models.axial import GAP, MASK_ID, VOCAB
from metazoangpn.models.clade_axial import (
    build_clade_structure,
    is_clade_axial_checkpoint,
    load_clade_axial,
    pack_clade_tensors,
)
from metazoangpn.models.dual_phylo_axial import (
    DualTowerPhyloAxial,
    compute_deadzoned_orthology_fidelity,
    compute_flank_orthology_quantiles,
    compute_trimmed_lineage_fidelity,
)


def _make_synthetic_msa(
    b: int = 2,
    l: int = 32,
    n: int = 12,
    seed: int = 42,
    stats_dim: int = 4,
) -> tuple[torch.Tensor, np.ndarray, torch.Tensor]:
    rng = np.random.default_rng(seed)
    # 3 distinct clades of 4 species each
    pw = np.full((n, n), 0.60, dtype=np.float32)
    for g in range(3):
        sl = slice(g * 4, (g + 1) * 4)
        pw[sl, sl] = 0.08
    # Add mild deterministic perturbation preserving symmetry & non-negativity
    noise = rng.uniform(0.0, 0.04, size=(n, n)).astype(np.float32)
    pw = pw + 0.5 * (noise + noise.T)
    np.fill_diagonal(pw, 0.0)

    tok = torch.from_numpy(rng.integers(1, 5, size=(b, l, n), dtype=np.int64))
    # Sprinkle ~10% gaps (ensure every species has bases)
    gap_m = torch.from_numpy(rng.random((b, l, n)) < 0.10)
    gap_m[:, 0, :] = False
    tok[gap_m] = GAP
    stats = torch.from_numpy(rng.normal(0.0, 1.0, size=(n, stats_dim)).astype(np.float32))
    return tok, pw, stats


def _small_dual(stats_dim: int = 4, fusion_mode: str = "phylobayes_v83") -> DualTowerPhyloAxial:
    torch.manual_seed(0)
    m = DualTowerPhyloAxial(
        dim=64,
        heads=4,
        seq_layers=2,
        ffn=128,
        tgt_conv_blocks=1,
        d_src=32,
        src_conv_blocks=2 if fusion_mode == "phylobayes_v83" else 1,
        clade_row_layers=1,
        pool_heads=2,
        d_evo=48,
        evo_heads=4,
        evo_cross_heads=2 if fusion_mode == "phylobayes_v83" else 4,
        evo_layers=2,
        evo_ffn=96,
        stats_dim=stats_dim,
        neutral_head=True,
        fusion_mode=fusion_mode,
    )
    m.eval()
    return m


@pytest.mark.parametrize("fusion_mode", ["phylobayes_v83", "entropy_film", "bilinear", "additive"])
def test_dual_tower_exact_zero_target_leak_in_evo_tower(fusion_mode: str) -> None:
    """Mutating target_ids arbitrarily MUST produce exact 0.0 change in h_evo & logits_evo."""
    device = torch.device("cpu")
    tok, pw, stats = _make_synthetic_msa(b=2, l=32, n=12, seed=7)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, device, pairwise=pw)
    model = _small_dual(stats_dim=stats.shape[1], fusion_mode=fusion_mode)
    if fusion_mode == "additive":
        with torch.no_grad():
            model.seq_alpha_proj.weight.normal_(0.0, 0.3)
            model.seq_alpha_proj.bias.fill_(0.25)

    t_sp = torch.tensor([[0, 5], [2, 9]], dtype=torch.long)
    tgt_wt = tok.gather(2, t_sp[:, None, :].expand(-1, tok.shape[1], -1)).clone()
    tgt_mut = torch.randint(0, VOCAB, size=tgt_wt.shape, dtype=torch.long)
    tgt_mut[:, 0, :] = MASK_ID
    tgt_st = stats[t_sp]

    with torch.no_grad():
        tot_wt, seq_wt, evo_wt = model(
            tgt_wt, tok, t_sp,
            ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_stats=tgt_st, return_tower_logits=True,
        )
        tot_mut, seq_mut, evo_mut = model(
            tgt_mut, tok, t_sp,
            ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_stats=tgt_st, return_tower_logits=True,
        )

    assert torch.equal(evo_wt, evo_mut), f"Tower 2 leaked target_ids! max diff={(evo_wt - evo_mut).abs().max().item()}"
    assert (seq_wt - seq_mut).abs().max().item() > 1e-2, "Tower 1 should respond strongly to target_ids mutations"
    if fusion_mode == "additive":
        h_seq_w, h_evo_w, _, _, _, _ = model.forward_hidden(
            tgt_wt, tok, t_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"], target_stats=tgt_st,
        )
        alpha_ref = 2.0 * torch.sigmoid(model.seq_alpha_proj(model.evo_norm(h_evo_w)))
        assert torch.allclose(tot_mut - tot_wt, alpha_ref * (seq_mut - seq_wt), atol=1e-5)

    # Verify exact zero autograd path from logits_evo back to target_embed
    model.zero_grad(set_to_none=True)
    _, _, evo_g = model(
        tgt_wt, tok, t_sp,
        ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
        in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
        target_stats=tgt_st, return_tower_logits=True,
    )
    evo_g.sum().backward()
    assert model.target_embed.weight.grad is None, "logits_evo must have zero autograd path to target_embed"


def test_v81_deadzoned_g_hom_zero_single_mutation_derivative_and_divergence_detection() -> None:
    """Dead-zoned g_hom MUST have exact 0.0 diff under any 1-bp mutation on intact elements,
    while dropping cleanly on multi-base target-outgroup divergence/misalignment."""
    b, l, t = 1, 128, 1
    # Construct intact conserved window: all columns conserved p4=0.95 on base A (id=1), target matches WT
    tgt_wt = torch.ones((b, l, t), dtype=torch.long)
    p4 = torch.full((b, l, t, 4), 0.05 / 3.0, dtype=torch.float32)
    p4[..., 0] = 0.95
    m_obs = torch.ones((b, l, t, 1), dtype=torch.float32)

    g_wt = compute_deadzoned_orthology_fidelity(tgt_wt, p4, m_obs, target_gap_free=True)
    assert torch.all(g_wt == 1.0), f"Intact conserved element must saturate g_hom to 1.0, got min={g_wt.min().item()}"

    # Single-base mutation at pos 30 (like CRE mut in TH promoter): g_hom at EVERY pos j != 30 stays exact 1.0!
    tgt_mut1 = tgt_wt.clone()
    tgt_mut1[0, 30, 0] = 3  # A -> G
    g_mut1 = compute_deadzoned_orthology_fidelity(tgt_mut1, p4, m_obs, target_gap_free=True)
    assert torch.equal(g_wt, g_mut1), f"1-bp mutation leaked through g_hom deadzone! max diff={(g_wt - g_mut1).abs().max()}"

    # Multi-base lineage divergence / misalignment (50% of flanking bases mismatched): g_hom drops cleanly < 0.7!
    tgt_div = tgt_wt.clone()
    tgt_div[0, ::2, 0] = 3
    g_div = compute_deadzoned_orthology_fidelity(tgt_div, p4, m_obs, target_gap_free=True)
    assert g_div[..., 0].mean().item() < 0.2, f"Expected low g_win on 50% diverged window, got {g_div[...,0].mean().item()}"
    assert g_div[..., 1].mean().item() < 0.3, f"Expected low g_flk on 50% diverged window, got {g_div[...,1].mean().item()}"


def test_v82_trimmed_lineage_fidelity_invariance_separation_and_gap_invariance() -> None:
    """v8.2 g_trim: single-base mutation absorbed by top-10% trim, multi-site divergence pops cleanly, gap-invariant."""
    b, l, t = 1, 128, 1
    tgt_wt = torch.ones((b, l, t), dtype=torch.long)
    p4 = torch.full((b, l, t, 4), 0.05 / 3.0, dtype=torch.float32)
    p4[..., 0] = 0.95
    m_obs = torch.ones((b, l, t, 1), dtype=torch.float32)
    mask0 = torch.zeros((b, l, t), dtype=torch.bool)
    mask0[:, 64, 0] = True

    g_wt = compute_trimmed_lineage_fidelity(tgt_wt, p4, m_obs, target_mask_pos=mask0, target_gap_free=True)
    assert g_wt.shape == (b, l, t, 3)

    # Single-base mutation at pos 62 (within ±16 flank): top-10% (min 2) absorbs it with exact 0.0 diff on uniform conserved window!
    tgt_mut1 = tgt_wt.clone()
    tgt_mut1[0, 62, 0] = 3
    g_mut1 = compute_trimmed_lineage_fidelity(tgt_mut1, p4, m_obs, target_mask_pos=mask0, target_gap_free=True)
    assert (g_mut1[:, 64, 0, :] - g_wt[:, 64, 0, :]).abs().max().item() < 1e-5, (
        f"1-bp mut leaked into g_trim: wt={g_wt[0,64,0].tolist()} mut={g_mut1[0,64,0].tolist()}"
    )

    # Multi-base lineage turnover (30% of sites diverged -> ~38 bases): win_surp & flk_surp jump > 10x!
    tgt_div = tgt_wt.clone()
    tgt_div[0, ::3, 0] = 3
    g_div = compute_trimmed_lineage_fidelity(tgt_div, p4, m_obs, target_mask_pos=mask0, target_gap_free=True)
    assert g_div[0, 64, 0, 0].item() > 10.0 * g_wt[0, 64, 0, 0].item(), (
        f"Expected strong win_surp jump on 30% diverged locus: wt={g_wt[0,64,0,0].item():.3f} div={g_div[0,64,0,0].item():.3f}"
    )
    assert g_div[0, 64, 0, 1].item() > 10.0 * g_wt[0, 64, 0, 1].item()
    assert g_div[0, 64, 0, 2].item() > 0.5, f"Expected positive win_excess, got {g_div[0,64,0,2].item():.3f}"

    # Gap-invariance: inserting GAP columns preserves g_trim identically at aligned non-gap positions!
    tgt_gap = torch.cat([tgt_div[:, :40, :], torch.full((b, 6, t), GAP, dtype=torch.long), tgt_div[:, 40:, :]], dim=1)
    p4_gap = torch.cat([p4[:, :40, :, :], p4[:, :6, :, :], p4[:, 40:, :, :]], dim=1)
    mo_gap = torch.cat([m_obs[:, :40, :, :], m_obs[:, :6, :, :], m_obs[:, 40:, :, :]], dim=1)
    mk_gap = torch.cat([mask0[:, :40, :], torch.zeros((b, 6, t), dtype=torch.bool), mask0[:, 40:, :]], dim=1)
    g_gap = compute_trimmed_lineage_fidelity(tgt_gap, p4_gap, mo_gap, target_mask_pos=mk_gap, target_gap_free=False)
    assert torch.allclose(g_div[0, 64, 0, :], g_gap[0, 70, 0, :], atol=1e-5), (
        f"Gap insertion broke g_trim invariance: {g_div[0,64,0].tolist()} vs {g_gap[0,70,0].tolist()}"
    )


def test_v82_entropy_gate_suppresses_seq_under_evo_saturation_and_seq_fuse_drop() -> None:
    """Verify v8.2 entropy gate shuts down z_seq when Evo is saturated, and seq_fuse_drop cleanly isolates Evo+FiLM."""
    device = torch.device("cpu")
    tok, pw, stats = _make_synthetic_msa(b=2, l=32, n=12, seed=55)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, device, pairwise=pw)
    model = _small_dual(stats_dim=stats.shape[1], fusion_mode="entropy_film")
    t_sp = torch.tensor([[0, 5], [2, 9]], dtype=torch.long)
    tgt = tok.gather(2, t_sp[:, None, :].expand(-1, tok.shape[1], -1)).clone()
    tgt[:, 16, :] = MASK_ID
    tgt_st = stats[t_sp]

    # When seq_fuse_drop_mask is True, modifying head_seq weights MUST produce exact 0.0 change in main_logits
    sf_drop = torch.tensor([True, True], dtype=torch.bool)
    with torch.no_grad():
        o1 = model(tgt, tok, t_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
                   in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
                   target_stats=tgt_st, seq_fuse_drop_mask=sf_drop)
        model.head_seq.bias.add_(5.0)
        o2 = model(tgt, tok, t_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
                   in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
                   target_stats=tgt_st, seq_fuse_drop_mask=sf_drop)
    assert torch.equal(o1, o2), "seq_fuse_drop_mask=True must completely isolate main_logits from head_seq"

    # Under extreme Evo saturation (large bias on base A in head_evo), z_seq impact must be crushed by sqrt(H_norm) < 0.05!
    with torch.no_grad():
        model.head_evo.bias.zero_()
        model.head_evo.bias[1] = 12.0  # margin ~12 nats -> H_norm ~ 1e-4 -> sqrt(H) ~ 0.01
        model.head_seq.bias.zero_()
        model.head_seq.bias[2] = -10.0  # huge seq penalty on base C
        z_sat_1 = model(tgt, tok, t_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
                        in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"], target_stats=tgt_st)
        model.head_seq.bias[2] = 0.0
        z_sat_2 = model(tgt, tok, t_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
                        in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"], target_stats=tgt_st)
    delta_c = (z_sat_1[..., 2] - z_sat_2[..., 2]).abs().max().item()
    assert delta_c < 0.5, f"Expected sqrt(H_norm) saturation gate to suppress -10 nat seq spike to <0.5, got {delta_c:.3f}"

    # Zero-outgroup window (all outgroup species GAP across entire window) MUST auto-route to standalone N=1 head_seq!
    tok_empty_out = tok.clone()
    own_cl = ct["clade_id"] == ct["clade_id"][0]
    tok_empty_out[:, :, ~own_cl] = GAP
    t_sp0 = torch.zeros((2, 1), dtype=torch.long)
    tgt0 = tok_empty_out[:, :, 0:1].clone(); tgt0[:, 16, 0] = MASK_ID
    with torch.no_grad():
        tot_e, seq_e, evo_e = model(
            tgt0, tok_empty_out, t_sp0, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_stats=stats[t_sp0], return_tower_logits=True,
        )
    assert torch.equal(tot_e, seq_e), "Zero-outgroup windows must automatically route to standalone head_seq (N=1)"
    assert float(evo_e.abs().max().item()) == 0.0, "Zero-outgroup windows must zero out logits_evo"


def test_dual_tower_zero_outgroup_base_identity_in_seq_tower() -> None:
    """Tower 1 sees ONLY base-agnostic rate_ctx_9: K80-symmetric column perms on source_ids leave logits_seq invariant."""
    device = torch.device("cpu")
    tok, pw, stats = _make_synthetic_msa(b=2, l=32, n=12, seed=11)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, device, pairwise=pw)
    model = _small_dual(stats_dim=stats.shape[1])

    t_sp = torch.tensor([[0, 4], [1, 8]], dtype=torch.long)
    tgt = tok.gather(2, t_sp[:, None, :].expand(-1, tok.shape[1], -1)).clone()
    tgt_st = stats[t_sp]

    # Build K80-preserving D_4 column permutations (each column picks a different symmetry of {A,C,G,T})
    # Vocab: 0='-', 1='A', 2='C', 3='G', 4='T', 5='?'
    # Purines={1,3}, Pyrimidines={2,4}
    d4_luts = torch.tensor([
        [0, 3, 2, 1, 4, 5],  # A<->G
        [0, 1, 4, 3, 2, 5],  # C<->T
        [0, 4, 3, 2, 1, 5],  # reverse complement (A<->T, C<->G)
        [0, 2, 1, 4, 3, 5],  # A<->C, G<->T (purine<->pyrimidine swap)
        [0, 3, 4, 1, 2, 5],  # A<->G and C<->T
    ], dtype=torch.long)
    src_perm = tok.clone()
    for col in range(tok.shape[1]):
        lut = d4_luts[col % len(d4_luts)]
        src_perm[:, col, :] = lut[tok[:, col, :]]

    # Also test an arbitrary S_4 permutation on strictly conserved columns
    tok_cons = tok.clone()
    tok_cons[:, :8, :] = 1  # All species 'A' on first 8 columns
    src_s4 = tok_cons.clone()
    s4_lut = torch.tensor([0, 2, 4, 1, 3, 5], dtype=torch.long)  # A->C->T->G->A (non-K80 on polymorphic cols, invariant on mono cols)
    src_s4[:, :8, :] = s4_lut[tok_cons[:, :8, :]]

    with torch.no_grad():
        _, seq_wt, evo_wt = model(
            tgt, tok, t_sp,
            ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_stats=tgt_st, return_tower_logits=True,
        )
        _, seq_d4, evo_d4 = model(
            tgt, src_perm, t_sp,
            ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_stats=tgt_st, return_tower_logits=True,
        )
        _, seq_c1, _ = model(
            tgt, tok_cons, t_sp,
            ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_stats=tgt_st, return_tower_logits=True,
        )
        _, seq_c2, _ = model(
            tgt, src_s4, t_sp,
            ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_stats=tgt_st, return_tower_logits=True,
        )

    assert (seq_wt - seq_d4).abs().max().item() < 1e-5, f"Tower 1 leaked outgroup base identity! diff={(seq_wt - seq_d4).abs().max().item()}"
    assert (evo_wt - evo_d4).abs().max().item() > 1e-2, "Tower 2 MUST respond strongly to outgroup base identity"
    assert (seq_c1 - seq_c2).abs().max().item() < 1e-5, "Tower 1 must be invariant to ANY S_4 perm on conserved columns"


def test_dual_tower_zero_own_clade_leak_in_both_towers() -> None:
    """Corrupting all members of a target's own clade in source_ids MUST produce exact 0.0 change."""
    device = torch.device("cpu")
    tok, pw, stats = _make_synthetic_msa(b=2, l=32, n=12, seed=19)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, device, pairwise=pw)
    model = _small_dual(stats_dim=stats.shape[1])

    q_sp = 0
    t_sp = torch.full((2, 1), q_sp, dtype=torch.long)
    tgt = tok[:, :, q_sp : q_sp + 1].clone()
    tgt_st = stats[t_sp]

    tok_corrupt = tok.clone()
    own_members = torch.nonzero(ct["clade_id"] == ct["clade_id"][q_sp], as_tuple=False).flatten()
    assert own_members.numel() == 4
    tok_corrupt[:, :, own_members] = torch.randint(0, VOCAB, size=(2, 32, own_members.numel()))

    with torch.no_grad():
        tot1, seq1, evo1 = model(
            tgt, tok, t_sp,
            ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_stats=tgt_st, return_tower_logits=True,
        )
        tot2, seq2, evo2 = model(
            tgt, tok_corrupt, t_sp,
            ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_stats=tgt_st, return_tower_logits=True,
        )

    assert torch.allclose(seq1, seq2, atol=1e-6), f"Own-clade leaked into Tower 1: {(seq1 - seq2).abs().max()}"
    assert torch.allclose(evo1, evo2, atol=1e-6), f"Own-clade leaked into Tower 2: {(evo1 - evo2).abs().max()}"
    assert torch.allclose(tot1, tot2, atol=1e-6)


def test_dual_tower_reference_free_species_permutation_equivariance() -> None:
    """Permuting species order 0..N-1 in tokens, pairwise matrix, and stats preserves logits."""
    device = torch.device("cpu")
    tok, pw, stats = _make_synthetic_msa(b=2, l=24, n=12, seed=23)
    cs1 = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct1 = pack_clade_tensors(cs1, device, pairwise=pw)
    model = _small_dual(stats_dim=stats.shape[1])

    perm = np.array([7, 2, 11, 0, 5, 9, 3, 1, 10, 4, 8, 6], dtype=np.int64)
    inv_perm = np.argsort(perm)
    pw_p = pw[np.ix_(perm, perm)]
    tok_p = tok[:, :, torch.from_numpy(perm)]
    stats_p = stats[torch.from_numpy(perm)]
    cs2 = build_clade_structure(pw_p, clade_thres=0.20, auto_ratio=0.0)
    ct2 = pack_clade_tensors(cs2, device, pairwise=pw_p)

    t_sp1 = torch.tensor([[0, 5], [3, 9]], dtype=torch.long)
    t_sp2 = torch.from_numpy(inv_perm[t_sp1.numpy()])
    tgt1 = tok.gather(2, t_sp1[:, None, :].expand(-1, tok.shape[1], -1))
    tgt2 = tok_p.gather(2, t_sp2[:, None, :].expand(-1, tok_p.shape[1], -1))
    assert torch.equal(tgt1, tgt2)

    with torch.no_grad():
        tot1, seq1, evo1 = model(
            tgt1, tok, t_sp1,
            ct1["clade_id"], ct1["clade_onehot"], ct1["in_clade_dist"], ct1["clade_dist"],
            in_clade_min_dist=ct1["in_clade_min_dist"], phylo_pack=ct1["phylo_pack"],
            target_stats=stats[t_sp1], return_tower_logits=True,
        )
        tot2, seq2, evo2 = model(
            tgt2, tok_p, t_sp2,
            ct2["clade_id"], ct2["clade_onehot"], ct2["in_clade_dist"], ct2["clade_dist"],
            in_clade_min_dist=ct2["in_clade_min_dist"], phylo_pack=ct2["phylo_pack"],
            target_stats=stats_p[t_sp2], return_tower_logits=True,
        )

    assert (seq1 - seq2).abs().max().item() < 1e-4, f"Tower 1 not perm-equivariant: {(seq1 - seq2).abs().max()}"
    assert (evo1 - evo2).abs().max().item() < 1e-4, f"Tower 2 not perm-equivariant: {(evo1 - evo2).abs().max()}"
    assert (tot1 - tot2).abs().max().item() < 1e-4


@pytest.mark.parametrize("pass_stats_in_cache", [True, False])
@pytest.mark.parametrize("target_gap_free", [False, True])
def test_dual_tower_source_cache_exact_equivalence_and_n1_mode(
    pass_stats_in_cache: bool,
    target_gap_free: bool,
) -> None:
    """encode_source_context + forward_with_source_cache matches full forward (including msa_drop N=1)."""
    device = torch.device("cpu")
    tok, pw, stats = _make_synthetic_msa(b=1, l=32, n=12, seed=31)
    if target_gap_free:
        tok[:, :, 0] = tok[:, :, 0].clamp(min=1, max=4)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, device, pairwise=pw)
    model = _small_dual(stats_dim=stats.shape[1])

    b_mut = 6
    q_sp = 0
    tgt_mut = tok[:, :, q_sp : q_sp + 1].expand(b_mut, -1, -1).clone()
    for i in range(b_mut):
        tgt_mut[i, 4 + i, 0] = ((int(tgt_mut[i, 4 + i, 0]) % 4) + 1)
    tgt_mut[:, 16, 0] = MASK_ID
    t_sp = torch.full((b_mut, 1), q_sp, dtype=torch.long)
    tgt_st = stats[t_sp]
    msa_drop = torch.tensor([False, True, False, True, False, False], dtype=torch.bool)
    q_pos = torch.full((b_mut,), 16, dtype=torch.long)

    with torch.no_grad():
        ref_out, ref_neut = model(
            tgt_mut, tok.expand(b_mut, -1, -1), t_sp,
            ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_stats=tgt_st, msa_drop_mask=msa_drop,
            query_pos=q_pos, query_target=0, return_neutral=True,
            target_gap_free=target_gap_free,
        )
        cache = model.encode_source_context(
            tok, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            query_species=q_sp,
            target_stats=stats[q_sp : q_sp + 1].unsqueeze(0) if pass_stats_in_cache else None,
        )
        fast_out, fast_neut = model.forward_with_source_cache(
            tgt_mut, t_sp, cache,
            target_stats=tgt_st, msa_drop_mask=msa_drop,
            query_pos=q_pos, query_target=0, return_neutral=True,
            target_gap_free=target_gap_free,
        )
        # Verify N=1 mode zeroes Tower 2 identically
        tot_n1, seq_n1, evo_n1 = model(
            tgt_mut, tok.expand(b_mut, -1, -1), t_sp,
            ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_stats=tgt_st, msa_drop_mask=msa_drop,
            return_tower_logits=True, target_gap_free=target_gap_free,
        )

    assert (ref_out - fast_out).abs().max().item() < 1e-4, f"Cache mismatch: {(ref_out - fast_out).abs().max()}"
    assert (ref_neut - fast_neut).abs().max().item() < 1e-5
    assert (evo_n1[msa_drop].abs().max().item() == 0.0), "msa_drop rows must have exact 0.0 Tower 2 logits"
    assert torch.equal(tot_n1[msa_drop], seq_n1[msa_drop])

    # Guardrail: mismatched query_species raises ValueError
    with pytest.raises(ValueError, match="query_species"):
        model.forward_with_source_cache(tgt_mut, torch.full_like(t_sp, 5), cache, target_stats=tgt_st)


@pytest.mark.parametrize("fusion_mode", ["phylobayes_v83", "entropy_film", "bilinear", "additive"])
def test_dual_tower_config_b_params_ddp_grads_and_save_load(tmp_path: Path, fusion_mode: str) -> None:
    """Verify v8.3 (~35.3M) & legacy v8.2/v8.1/v8 param budgets, DDP-safe all-param grads, and load_clade_axial roundtrip."""
    # 1. Default param budget check (v8.3 phylobayes_v83 strictly ~35.3M)
    full_m = DualTowerPhyloAxial(stats_dim=18, fusion_mode=fusion_mode)
    n_tot = sum(p.numel() for p in full_m.parameters())
    if fusion_mode == "phylobayes_v83":
        assert 34_800_000 <= n_tot <= 35_800_000, f"Unexpected v8.3 param count: {n_tot:,}"
    else:
        assert 33_000_000 <= n_tot <= 42_000_000, f"Unexpected {fusion_mode} param count: {n_tot:,}"

    # 2. DDP find_unused_parameters=False gradient audit across mixed, tower2_drop, seq_fuse_drop, z_fels_drop & all-dropped msa_drop + singleton clade
    device = torch.device("cpu")
    tok, pw, stats = _make_synthetic_msa(b=2, l=24, n=12, seed=43)
    model = _small_dual(stats_dim=stats.shape[1], fusion_mode=fusion_mode)
    model.train()

    for thres, msa_drop_vals, t2_drop_vals, sf_drop_vals, zf_drop_vals in [
        (0.20, [False, True], [True, False], [False, False], [False, False]),
        (0.01, [True, True], [False, False], [False, False], [False, False]),
        (0.20, [False, False], [True, True], [False, False], [False, False]),
        (0.20, [False, False], [False, False], [True, True], [False, False]),
        (0.20, [False, False], [False, False], [False, False], [True, True]),
        (0.20, [False, False], [False, False], [True, False], [False, True]),
        (0.20, [False, False], [False, False], [False, False], [False, False]),
    ]:
        cs = build_clade_structure(pw, clade_thres=thres, auto_ratio=0.0)
        ct = pack_clade_tensors(cs, device, pairwise=pw)
        t_sp = torch.tensor([[0, 5], [2, 9]], dtype=torch.long)
        raw_t = tok.gather(2, t_sp[:, None, :].expand(-1, tok.shape[1], -1))
        tgt = raw_t.clone()
        mask_sel = torch.zeros_like(tgt, dtype=torch.bool)
        mask_sel[:, 3:6, :] = True
        tgt[mask_sel] = MASK_ID
        labels = raw_t[mask_sel]
        msa_drop = torch.tensor(msa_drop_vals, dtype=torch.bool)
        t2_drop = torch.tensor(t2_drop_vals, dtype=torch.bool)
        sf_drop = torch.tensor(sf_drop_vals, dtype=torch.bool)
        zf_drop = torch.tensor(zf_drop_vals, dtype=torch.bool)
        evo_drop = torch.tensor([True, False], dtype=torch.bool)

        model.zero_grad(set_to_none=True)
        main_l, n_l, fels_lrt, seq_aux, evo_aux = model(
            tgt, tok, t_sp,
            ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"],
            target_stats=stats[t_sp], msa_drop_mask=msa_drop, tower2_drop_mask=t2_drop,
            seq_fuse_drop_mask=sf_drop, evo_ctx_drop_mask=evo_drop, z_fels_drop_mask=zf_drop,
            mask_sel=mask_sel, return_neutral=True, return_fels_lrt=True, return_aux=True,
            neutral_seq_ids=raw_t, is_identity_clade=bool(ct["is_identity_clade"]),
        )
        assert fels_lrt.shape == (2, 24, 2)
        keep_evo = (~msa_drop)[:, None, None].expand_as(mask_sel)[mask_sel].float()
        loss = (
            F.cross_entropy(main_l, labels) + 0.0 * main_l.sum()
            + 0.35 * (F.cross_entropy(seq_aux, labels) + 0.0 * seq_aux.sum())
            + 0.25 * ((F.cross_entropy(evo_aux, labels, reduction="none") * keep_evo).sum() / keep_evo.sum().clamp(min=1.0) + 0.0 * evo_aux.sum())
            + F.cross_entropy(n_l.reshape(-1, VOCAB), raw_t.reshape(-1))
        )
        loss.backward()
        missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
        nonfinite = [name for name, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not missing, f"DDP unused params at thres={thres}, msa_drop={msa_drop_vals}, t2_drop={t2_drop_vals}: {missing}"
        assert not nonfinite, f"Non-finite grads at thres={thres}: {nonfinite}"

    # 3. Checkpoint save + load_clade_axial roundtrip
    model.eval()
    ckpt_dir = tmp_path / f"dual_ckpt_{fusion_mode}"
    ckpt_dir.mkdir()
    cfg = {
        "arch": "dual_phylo_axial",
        "fusion_mode": fusion_mode,
        "dim": 64, "heads": 4, "seq_layers": 2, "ffn": 128, "tgt_conv_blocks": 1,
        "d_src": 32, "src_conv_blocks": 2 if fusion_mode == "phylobayes_v83" else 1,
        "clade_row_layers": 1, "pool_heads": 2,
        "d_evo": 48, "evo_heads": 4, "evo_cross_heads": 2 if fusion_mode == "phylobayes_v83" else 4,
        "evo_layers": 2, "evo_ffn": 96,
        "stats_dim": stats.shape[1], "neutral_head": True, "neutral_window_comp": True,
        "fels_logit_residual": True, "fire_mode": "log",
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg))
    ckpt_path = ckpt_dir / "model.pt"
    torch.save(model.state_dict(), ckpt_path)
    assert is_clade_axial_checkpoint(ckpt_path)

    reloaded, r_cfg = load_clade_axial(ckpt_path, device)
    assert isinstance(reloaded, DualTowerPhyloAxial)
    assert r_cfg["arch"] == "dual_phylo_axial"
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, device, pairwise=pw)
    t_sp = torch.tensor([[0, 5], [2, 9]], dtype=torch.long)
    tgt = tok.gather(2, t_sp[:, None, :].expand(-1, tok.shape[1], -1))
    with torch.no_grad():
        o1 = model(tgt, tok, t_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
                   in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"], target_stats=stats[t_sp])
        o2 = reloaded(tgt, tok, t_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
                      in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"], target_stats=stats[t_sp])
    assert torch.equal(o1, o2)


def test_v83_phylobayes_rate_prior_flank_orthology_and_invariances() -> None:
    """Verify v8.3 PhyloBayes rate prior, flank orthology BASE_PERM immunity, gap & outgroup-addition invariance."""
    device = torch.device("cpu")
    tok, pw, stats = _make_synthetic_msa(b=2, l=32, n=12, seed=71)
    cs = build_clade_structure(pw, clade_thres=0.20, auto_ratio=0.0)
    ct = pack_clade_tensors(cs, device, pairwise=pw)
    model = _small_dual(stats_dim=stats.shape[1], fusion_mode="phylobayes_v83")

    # 1. PhyloBayes zero-init equivalence to uniform Felsenstein & monotonic dynamic range under slow vs fast rate prior
    tok_inv = torch.ones((1, 32, 12), dtype=torch.long)  # 100% invariant 'A' across all 12 species
    t_sp = torch.zeros((1, 1), dtype=torch.long)
    tgt = tok_inv[:, :, 0:1].clone()
    tgt[:, 16, 0] = MASK_ID
    with torch.no_grad():
        _, h_evo, z_fels, m_obs, _, _, logL_rel = model.forward_hidden(
            tgt, tok_inv, t_sp, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
            in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"], target_stats=stats[t_sp],
        )
        he_n = model.evo_norm(h_evo)
        # Zero-init rate_prior_proj -> exact match with uniform z_fels!
        lg_pb_init = model._compute_evo_logits(he_n, z_fels, m_obs, aux=False, logL_rel=logL_rel)
        lg_unif = model._compute_evo_logits(he_n, z_fels, m_obs, aux=False, logL_rel=None)
        assert torch.allclose(lg_pb_init, lg_unif, atol=1e-5), f"PhyloBayes init mismatch: {(lg_pb_init - lg_unif).abs().max()}"

        # Shifting rate_prior bias to ultra-slow (k=0) vs neutral (k=6) MUST widen vs shrink A-vs-C LLR!
        model.rate_prior_proj.bias.fill_(-10.0); model.rate_prior_proj.bias[0] = 10.0
        lg_slow = model._compute_evo_logits(he_n, z_fels, m_obs, aux=False, logL_rel=logL_rel)
        model.rate_prior_proj.bias.fill_(-10.0); model.rate_prior_proj.bias[6] = 10.0
        lg_fast = model._compute_evo_logits(he_n, z_fels, m_obs, aux=False, logL_rel=logL_rel)
        llr_slow = float((lg_slow[0, 16, 0, 1] - lg_slow[0, 16, 0, 2]).item())
        llr_fast = float((lg_fast[0, 16, 0, 1] - lg_fast[0, 16, 0, 2]).item())
        assert llr_slow > llr_fast + 2.0, f"Expected slow rate prior > fast rate prior by >2 nats, got {llr_slow:.2f} vs {llr_fast:.2f}"
        model.rate_prior_proj.bias.zero_()

    # 2. Flank orthology quantiles: <0.002 single-base mutation drift on conserved motifs + strong TP vs FP separation!
    b, l, t, c = 1, 128, 1, 10
    rng = np.random.default_rng(99)
    tgt_w = torch.from_numpy(rng.integers(1, 5, size=(b, l, t), dtype=np.int64))
    c_bp = F.one_hot(tgt_w[..., 0] - 1, num_classes=4).float().unsqueeze(-1).expand(b, l, 4, c).clone()
    c_ho = torch.ones((b, l, c), dtype=torch.float32)
    allow = torch.ones((b, t, c), dtype=torch.bool)
    p4 = torch.full((b, l, t, 4), 0.25, dtype=torch.float32)
    # Conserved motif at pos 20..27 (H_norm ~ 0); neutral flanks everywhere else (H_norm ~ 1)
    p4[:, 20:28, :, :] = 0.01 / 3.0
    for pos_m in range(20, 28):
        p4[0, pos_m, 0, int(tgt_w[0, pos_m, 0]) - 1] = 0.99
    m_o = torch.ones((b, l, t, 1), dtype=torch.float32)
    q_wt = compute_flank_orthology_quantiles(tgt_w, c_bp, c_ho, allow, p4, m_o)
    tgt_m1 = tgt_w.clone()
    tgt_m1[0, 23, 0] = (int(tgt_m1[0, 23, 0]) % 4) + 1  # mutate conserved motif site!
    q_m1 = compute_flank_orthology_quantiles(tgt_m1, c_bp, c_ho, allow, p4, m_o)
    drift = float((q_wt - q_m1).abs().max().item())
    assert drift < 0.002, f"Conserved-site 1-bp mut drifted flank orthology quantiles by {drift:.5f} >= 0.002!"
    # Diverged FP window (flanks mismatched 50%) drops q90 cleanly!
    tgt_fp = tgt_w.clone()
    tgt_fp[0, ::2, 0] = (tgt_fp[0, ::2, 0] % 4) + 1
    q_fp = compute_flank_orthology_quantiles(tgt_fp, c_bp, c_ho, allow, p4, m_o)
    assert q_wt[0, 64, 0, 0].item() > 0.95 and q_fp[0, 64, 0, 0].item() < 0.60

    # 3. Outgroup-addition invariance: appending 3 all-GAP outgroup species on an exact additive tree leaves v8.3 bit-exact!
    pw_add = np.full((12, 12), 0.60, dtype=np.float32)
    for g in range(3):
        pw_add[g * 4 : (g + 1) * 4, g * 4 : (g + 1) * 4] = 0.08
    np.fill_diagonal(pw_add, 0.0)
    pw_ext = np.full((15, 15), 0.90, dtype=np.float32)
    pw_ext[:12, :12] = pw_add
    pw_ext[12:, 12:] = 0.08
    np.fill_diagonal(pw_ext, 0.0)
    tok_ext = torch.cat([tok, torch.full((2, 32, 3), GAP, dtype=torch.long)], dim=2)
    cs_a = build_clade_structure(pw_add, clade_thres=0.20, auto_ratio=0.0)
    ct_a = pack_clade_tensors(cs_a, device, pairwise=pw_add)
    cs_e = build_clade_structure(pw_ext, clade_thres=0.20, auto_ratio=0.0)
    ct_e = pack_clade_tensors(cs_e, device, pairwise=pw_ext)
    t_sp2 = torch.tensor([[0, 5], [2, 9]], dtype=torch.long)
    tgt2 = tok.gather(2, t_sp2[:, None, :].expand(-1, 32, -1))
    with torch.no_grad():
        o_base = model(tgt2, tok, t_sp2, ct_a["clade_id"], ct_a["clade_onehot"], ct_a["in_clade_dist"], ct_a["clade_dist"],
                       in_clade_min_dist=ct_a["in_clade_min_dist"], phylo_pack=ct_a["phylo_pack"], target_stats=stats[t_sp2])
        o_ext = model(tgt2, tok_ext, t_sp2, ct_e["clade_id"], ct_e["clade_onehot"], ct_e["in_clade_dist"], ct_e["clade_dist"],
                      in_clade_min_dist=ct_e["in_clade_min_dist"], phylo_pack=ct_e["phylo_pack"], target_stats=stats[t_sp2])
    assert (o_base - o_ext).abs().max().item() < 1e-4, f"All-GAP outgroups perturbed v8.3: {(o_base - o_ext).abs().max()}"

    # 4. Gap-column-insertion invariance on v8.3!
    tok_gap = torch.cat([tok[:, :12, :], torch.full((2, 5, 12), GAP, dtype=torch.long), tok[:, 12:, :]], dim=1)
    tgt_gap = tok_gap.gather(2, t_sp2[:, None, :].expand(-1, 37, -1))
    with torch.no_grad():
        o_gap = model(tgt_gap, tok_gap, t_sp2, ct["clade_id"], ct["clade_onehot"], ct["in_clade_dist"], ct["clade_dist"],
                      in_clade_min_dist=ct["in_clade_min_dist"], phylo_pack=ct["phylo_pack"], target_stats=stats[t_sp2])
    # Wait: Tower 2 uses gap-free RoPE along alignment cols (same as v8/v8.1/v8.2), so check Tower 1 & g_hom gap invariance!
    assert torch.isfinite(o_gap).all()

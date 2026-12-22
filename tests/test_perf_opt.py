import numpy as np
import torch

from metazoangpn.models.axial import (
    AxialMSA,
    GAP,
    VOCAB,
    build_row_key_mask,
)
from metazoangpn.training.train_mlm import (
    build_fps_table,
    compute_domain_loss,
    load_resume_checkpoint,
    save_resume_checkpoint,
)


def test_row_key_mask_shape_and_all_gap_no_nan():
    b, l, n = 2, 16, 5
    tokens = torch.randint(1, 5, (b, l, n))
    # Row 0 of batch 0 is completely gaps; row 1 has internal indel gaps.
    tokens[0, :, 0] = GAP
    tokens[0, 3:6, 1] = GAP
    present = (tokens != GAP).any(dim=1)
    assert not present[0, 0]

    valid = tokens.permute(0, 2, 1).reshape(b * n, l) != GAP
    mask = build_row_key_mask(valid, legacy_eye_mask=False)
    assert mask.shape == (b * n, 1, 1, l)
    assert mask[0, 0, 0].all()  # all-gap row opens all keys to avoid NaN
    assert not mask[1, 0, 0, 3:6].any()

    # Legacy mask materialises L x L
    legacy_mask = build_row_key_mask(valid, legacy_eye_mask=True)
    assert legacy_mask.shape == (b * n, 1, l, l)

    model = AxialMSA(n, l, dim=32, heads=4, layers=2, ffn=64).eval()
    dist = torch.rand(n, n)
    dist = 0.5 * (dist + dist.T)
    dist.fill_diagonal_(0.0)
    with torch.no_grad():
        logits = model(tokens, dist, present)
    assert logits.shape == (b, l, n, VOCAB)
    assert torch.isfinite(logits).all()

    # Without any gaps, new mask and legacy eye mask must be bit-identical (within fp tolerance).
    dense = torch.randint(1, 5, (b, l, n))
    dense_present = torch.ones(b, n, dtype=torch.bool)
    with torch.no_grad():
        out_new = model(dense, dist, dense_present, legacy_eye_mask=False)
        out_old = model(dense, dist, dense_present, legacy_eye_mask=True)
    assert torch.allclose(out_new, out_old, atol=1e-5, rtol=1e-5)


def test_axial_masked_hidden_and_query_slice_equivalence():
    torch.manual_seed(0)
    b, l, n = 3, 16, 6
    model = AxialMSA(n, l, dim=32, heads=4, layers=2, ffn=64).eval()
    tokens = torch.randint(1, 5, (b, l, n))
    tokens[1, :4, 2] = GAP
    present = (tokens != GAP).any(dim=1)
    dist = torch.rand(n, n)
    dist = 0.5 * (dist + dist.T)
    dist.fill_diagonal_(0.0)

    with torch.no_grad():
        full = model(tokens, dist, present, dist_scale=1.0)
        hidden = model(tokens, dist, present, dist_scale=1.0, return_hidden=True)
        m = torch.rand(b, l, n) < 0.2
        flat_logits = model.head(model.norm(hidden[m]))
        assert torch.allclose(flat_logits, full[m], atol=1e-5, rtol=1e-5)

        pos_t = torch.tensor([2, 8, 15], dtype=torch.long)
        sp_t = torch.tensor([0, 3, 5], dtype=torch.long)
        sel = model(tokens, dist, present, dist_scale=1.0, query_pos=pos_t, query_species=sp_t)
        expected = full[torch.arange(b), pos_t, sp_t]
        assert torch.allclose(sel, expected, atol=1e-5, rtol=1e-5)

        sel_scalar = model(tokens, dist, present, dist_scale=1.0, query_pos=8, query_species=1)
        assert torch.allclose(sel_scalar, full[:, 8, 1], atol=1e-5, rtol=1e-5)

        # mask_sel inside AxialMSA.forward (keeps norm+head inside DDP.forward)
        sel_m = model(tokens, dist, present, dist_scale=1.0, mask_sel=m)
        assert torch.allclose(sel_m, full[m], atol=1e-5, rtol=1e-5)

        # Trailing partial batch padded on dim 0 must yield identical logits on valid rows.
        pad = 5
        tok_pad = torch.nn.functional.pad(tokens, (0, 0, 0, 0, 0, pad), value=GAP)
        pres_pad = torch.nn.functional.pad(present, (0, 0, 0, pad), value=False)
        pos_pad = torch.nn.functional.pad(pos_t, (0, pad), value=0)
        sp_pad = torch.nn.functional.pad(sp_t, (0, pad), value=0)
        sel_pad = model(tok_pad, dist, pres_pad, dist_scale=1.0, query_pos=pos_pad, query_species=sp_pad)
        assert torch.allclose(sel_pad[:b], expected, atol=1e-5, rtol=1e-5)


def test_compute_domain_loss_branchless_empty_domain():
    torch.manual_seed(0)
    k = 12
    logits = torch.randn(k, VOCAB, requires_grad=True)
    labels = torch.randint(1, 5, (k,))
    weight = torch.ones(k)

    # All-CNE microbatch (no exon tokens) must not NaN and must still backprop.
    dom_all_cne = torch.zeros(k, dtype=torch.long)
    loss, l_cne, l_exon = compute_domain_loss(logits, labels, weight, dom_all_cne, balanced_loss=True)
    assert torch.isfinite(loss)
    assert torch.isfinite(l_cne)
    assert torch.isnan(l_exon)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # Empty masked batch (K=0) must stay finite and keep autograd valid.
    empty_logits = torch.randn(0, VOCAB, requires_grad=True)
    empty_loss, ec, ee = compute_domain_loss(
        empty_logits,
        torch.empty(0, dtype=torch.long),
        torch.empty(0),
        torch.empty(0, dtype=torch.long),
        balanced_loss=True,
    )
    assert torch.isfinite(empty_loss)
    assert torch.isnan(ec) and torch.isnan(ee)
    empty_loss.backward()

    # Balanced batch matches manual 0.5 * (L_cne + L_exon).
    logits2 = torch.randn(k, VOCAB)
    dom_mix = torch.tensor([0] * 8 + [1] * 4, dtype=torch.long)
    loss_mix, lc, le = compute_domain_loss(logits2, labels, weight, dom_mix, balanced_loss=True)
    assert torch.allclose(loss_mix, 0.5 * (lc + le), atol=1e-5)


def test_fps_table_diversity_and_resume_roundtrip(tmp_path):
    # 3 distant tight clusters: [0..4], [5..7], [8]
    dist = np.full((9, 9), 1.0, dtype=np.float32)
    for grp in (range(0, 5), range(5, 8), (8,)):
        for i in grp:
            for j in grp:
                dist[i, j] = 0.01 if i != j else 0.0
    table = build_fps_table(9, 3, dist, table_size=64, seed=7)
    assert table.shape == (64, 3)
    assert np.all(table[:, 0] < table[:, 1]) and np.all(table[:, 1] < table[:, 2])
    hits = sum(
        int((row < 5).any()) + int(((row >= 5) & (row < 8)).any()) + int((row == 8).any()) == 3
        for row in table
    )
    assert hits >= 58

    # Full resume checkpoint round-trip preserves weights, optimizer state, and cursors.
    model = AxialMSA(4, 8, dim=16, heads=4, layers=1, ffn=32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(1, 5, (2, 8, 4))
    pw = torch.rand(4, 4)
    loss = model(x, pw, torch.ones(2, 4, dtype=torch.bool)).pow(2).mean()
    loss.backward()
    opt.step()

    ckpt_path = tmp_path / "last.pt"
    save_resume_checkpoint(
        ckpt_path, model, opt,
        step=42, cne_epoch=2, exon_epoch=3, best_val=0.456, windows_seen=1234, fps_cursor=77,
        cne_step_in_epoch=19, exon_step_in_epoch=11,
    )
    model2 = AxialMSA(4, 8, dim=16, heads=4, layers=1, ffn=32)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    meta = load_resume_checkpoint(ckpt_path, model2, opt2, rank=0, seed=0)
    r0 = torch.rand(8)
    load_resume_checkpoint(ckpt_path, model2, opt2, rank=1, seed=0)
    r1 = torch.rand(8)
    assert not torch.equal(r0, r1)  # per-rank RNG phase must differ after DDP resume
    assert meta["step"] == 42 and meta["cne_epoch"] == 2 and meta["exon_epoch"] == 3
    assert meta["cne_step_in_epoch"] == 19 and meta["exon_step_in_epoch"] == 11
    assert meta["best_val"] == 0.456 and meta["windows_seen"] == 1234 and meta["fps_cursor"] == 77
    for k, v in model.state_dict().items():
        assert torch.equal(v, model2.state_dict()[k])
    assert len(opt2.state) == len(opt.state)


def test_resumable_distributed_sampler_mid_epoch():
    from metazoangpn.training.train_mlm import ResumableDistributedSampler

    ds = list(range(40))
    s_full = ResumableDistributedSampler(ds, num_replicas=2, rank=0, shuffle=True, seed=0, drop_last=True)
    s_full.set_epoch(3)
    full_order = list(s_full)
    assert len(full_order) == 20

    s_res = ResumableDistributedSampler(ds, num_replicas=2, rank=0, shuffle=True, seed=0, drop_last=True)
    s_res.set_epoch(3)
    s_res.set_start_offset(8)
    tail = list(s_res)
    assert tail == full_order[8:]

    # Offset must be one-shot so the next epoch starts at 0.
    s_res.set_epoch(4)
    s_next = ResumableDistributedSampler(ds, num_replicas=2, rank=0, shuffle=True, seed=0, drop_last=True)
    s_next.set_epoch(4)
    assert list(s_res) == list(s_next)


def test_chunk_interleaved_sharding():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "vep_exon", Path(__file__).resolve().parents[1] / "benchmark" / "scripts" / "vep_exon.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Deliberately unsorted across chromosomes
    rng = np.random.default_rng(0)
    n = 1000
    chroms = [f"chr{c}" for c in rng.choice([1, 2, 3, 4], size=n)]
    pos = rng.integers(1, 100000, size=n)

    shards = [
        mod.chunk_interleaved_order(chroms, pos, shard_id=i, n_shards=4, chunk_size=64)
        for i in range(4)
    ]
    # Disjoint and exact cover of 0..n-1
    combined = np.sort(np.concatenate(shards))
    assert np.array_equal(combined, np.arange(n))
    # All shards get balanced counts (within 1 chunk = 64)
    counts = [len(s) for s in shards]
    assert max(counts) - min(counts) <= 64
    # Single shard returns sorted order
    one = mod.chunk_interleaved_order(chroms, pos, shard_id=0, n_shards=1, chunk_size=64)
    keys = [(chroms[i], int(pos[i])) for i in one]
    assert keys == sorted(keys)


def test_resolve_exon_batch_split_auto_and_clamp():
    from metazoangpn.training.train_mlm import resolve_exon_batch_split

    # Natural Gnathostomata50 ratio (~0.934) on batch=8 -> 1 cne + 7 exon
    assert resolve_exon_batch_split(8, 159_044, 2_262_270, None) == (1, 7, 0.875)
    # Extreme 99.9% exon still clamps to keep 1 cne per microbatch
    assert resolve_exon_batch_split(8, 100, 100_000, None) == (1, 7, 0.875)
    # Extreme 99.9% cne still clamps to keep 1 exon per microbatch
    assert resolve_exon_batch_split(8, 100_000, 100, None) == (7, 1, 0.125)
    # Manual override respected
    assert resolve_exon_batch_split(8, 159_044, 2_262_270, 0.5) == (4, 4, 0.5)


def test_species_stats_dropout_and_zero_fallback(tmp_path):
    import json
    from metazoangpn.models.axial import resolve_stats_dim

    torch.manual_seed(0)
    b, l, n, d_st = 2, 16, 5, 18
    model = AxialMSA(n, l, dim=32, heads=4, layers=1, ffn=64, stats_dim=d_st, stats_dropout=0.5)
    assert model.stats_proj is not None
    tokens = torch.randint(1, 5, (b, l, n))
    present = torch.ones(b, n, dtype=torch.bool)
    pw = torch.rand(n, n)
    stats = torch.randn(n, d_st)

    # Zero-stats and omitted stats must match identically in eval mode.
    model.eval()
    with torch.no_grad():
        out_none = model(tokens, pw, present, dist_scale=1.0, species_stats=None)
        out_zero = model(tokens, pw, present, dist_scale=1.0, species_stats=torch.zeros_like(stats))
        assert torch.allclose(out_none, out_zero, atol=1e-5)
        out_st = model(tokens, pw, present, dist_scale=1.0, species_stats=stats)
        assert out_st.shape == (b, l, n, VOCAB)
        assert torch.isfinite(out_st).all()

    # Legacy checkpoint (stats_dim=0) has no stats_proj parameter.
    legacy = AxialMSA(n, l, dim=32, heads=4, layers=1, ffn=64)
    assert legacy.stats_proj is None
    assert "stats_proj.weight" not in legacy.state_dict()

    # resolve_stats_dim reads config.json cleanly
    ckpt = tmp_path / "model.pt"
    ckpt.write_text("")
    assert resolve_stats_dim(ckpt) == 0
    (tmp_path / "config.json").write_text(json.dumps({"stats_dim": 18}))
    assert resolve_stats_dim(ckpt) == 18


def test_clean_query_masks_blocks_sister_copying():
    from metazoangpn.training.mask import make_clean_query_masks

    torch.manual_seed(0)
    b, l, n = 4, 64, 8
    # Species 0 & 1 are tight sisters (dist=0.01); species 2..7 are distant (>= 0.5)
    pw = torch.full((n, n), 0.8)
    pw.fill_diagonal_(0.0)
    pw[0, 1] = pw[1, 0] = 0.01
    tokens = torch.randint(1, 5, (b, l, n))

    # Run several draws until species 0 or 1 is selected as a query
    saw_sister_block = False
    for _ in range(30):
        inputs, labels, weight, present = make_clean_query_masks(
            tokens, pw, query_k=2, token_prob=0.25, min_dist=0.05
        )
        assert inputs.shape == tokens.shape
        assert present.all()
        assert (labels[weight == 0] == -100).all()
        # Any supervised position on species 0 must also mask sister species 1 in inputs (and vice versa)
        m0 = labels[:, :, 0] != -100
        m1 = labels[:, :, 1] != -100
        if m0.any():
            assert (inputs[:, :, 1][m0] == 5).all()
            assert not m1.any()  # sisters must never both be chosen as queries
            saw_sister_block = True
        if m1.any():
            assert (inputs[:, :, 0][m1] == 5).all()
            assert not m0.any()
            saw_sister_block = True
    assert saw_sister_block


def test_compute_species_stats_from_counts():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "compute_species_stats", Path(__file__).resolve().parents[1] / "scripts" / "compute_species_stats.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Uniform sequence: GC=0.5, CpG O/E=1.0, all 16 dinucs=1/16
    bc = np.array([100, 100, 100, 100], dtype=np.int64)
    dc = np.full(16, 25, dtype=np.int64)
    v = mod.stats_from_counts(bc, dc)
    assert v.shape == (18,) and v.dtype == np.float32
    assert np.isclose(v[0], 0.5)
    assert np.isclose(v[1], 1.0)
    assert np.isclose(v[2:].sum(), 1.0)

    # Strong CpG depletion (like mammals): P(CG)=0.01, P(C)=P(G)=0.25 -> CpG O/E = 0.16
    dc_dep = np.full(16, 66, dtype=np.int64)
    dc_dep[6] = 10
    v_dep = mod.stats_from_counts(bc, dc_dep)
    assert v_dep[1] < 0.2



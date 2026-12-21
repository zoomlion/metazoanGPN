import torch

from metazoangpn.models.axial import AxialMSA, GAP, VOCAB
from metazoangpn.training.mask import make_masks


def test_forward_shape_and_mask():
    batch, length, n_species = 2, 16, 4
    model = AxialMSA(n_species, length, dim=32, heads=4, layers=1, ffn=64)
    tokens = torch.randint(1, 5, (batch, length, n_species))
    tokens[0, 0, 0] = GAP
    present = (tokens != GAP).any(dim=1)
    dist = torch.rand(batch, n_species, n_species)

    logits = model(tokens, dist, present)
    assert logits.shape == (batch, length, n_species, VOCAB)

    inputs, labels, weight, present = make_masks(tokens, 0.1, 0.2)
    assert inputs.shape == tokens.shape
    assert labels.shape == tokens.shape
    assert weight.shape == tokens.shape
    assert present.shape == (batch, n_species)
    assert labels[weight == 0].eq(-100).all()


def test_collate_different_n():
    from metazoangpn.data.panels import collate_panels

    a = {
        "tokens": torch.randint(1, 5, (8, 4)),
        "present": torch.ones(4, dtype=torch.bool),
        "dist": torch.rand(4, 4),
        "panel_id": "a",
    }
    b = {
        "tokens": torch.randint(1, 5, (8, 6)),
        "present": torch.ones(6, dtype=torch.bool),
        "dist": torch.rand(6, 6),
        "panel_id": "b",
    }
    batch = collate_panels([a, b])
    assert batch["tokens"].shape == (2, 8, 6)
    assert batch["present"].shape == (2, 6)
    assert batch["dist"].shape == (2, 6, 6)
    assert batch["panel_ids"] == ["a", "b"]
    assert not batch["present"][0, 4:].any()


def test_column_attention_broadcast_and_backward():
    from metazoangpn.models.axial import ColumnAttention

    torch.manual_seed(0)
    b, l, n, d, h = 2, 12, 8, 32, 4
    attn = ColumnAttention(d, h)
    x = torch.randn(b, l, n, d, requires_grad=True)
    dist = torch.rand(b, n, n)
    dist = 0.5 * (dist + dist.transpose(-1, -2))
    dist[:, range(n), range(n)] = 0.0
    present = torch.ones(b, n, dtype=torch.bool)
    present[0, -1] = False

    out = attn(x, dist, present, dist_scale=1.0)
    assert out.shape == (b, l, n, d)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_sample_species_indices_clade_balanced():
    from metazoangpn.training.train_mlm import sample_species_indices

    # 3 clades: sizes 5, 2, 1
    clades = torch.zeros(3, 8, dtype=torch.bool)
    clades[0, :5] = True
    clades[1, 5:7] = True
    clades[2, 7] = True
    g = torch.Generator().manual_seed(0)
    idx = sample_species_indices(8, 4, clades=clades, generator=g)
    assert idx.shape == (4,)
    assert idx.unique().numel() == 4
    # every clade must have at least one representative
    assert (clades[:, idx].sum(dim=1) >= 1).all()


def test_evaluate_cpu_deterministic():
    from types import SimpleNamespace
    from torch.utils.data import DataLoader
    from metazoangpn.training.train_mlm import evaluate

    torch.manual_seed(0)
    b, l, n = 2, 16, 6
    model = AxialMSA(n, l, dim=16, heads=4, layers=1, ffn=32)
    dist = torch.rand(n, n)
    dist = 0.5 * (dist + dist.T)
    dist.fill_diagonal_(0.0)
    batches = [
        {"tokens": torch.randint(1, 5, (b, l, n)), "domain": torch.tensor([0, 1])}
    ]
    loader = DataLoader(batches, batch_size=None)
    args = SimpleNamespace(
        val_batches=1, full_col_prob=0.1, token_prob=0.2, block_prob=0.0,
        clade_prob=0.0, clade_keep1_prob=0.0, clade_weight=False,
        col_weight=False, col_exp=1.0, col_floor=0.5, col_cov_k=4.0,
        balanced_loss=True,
    )
    r1 = evaluate(model, loader, dist, 1.0, torch.device("cpu"), args, None, None)
    r2 = evaluate(model, loader, dist, 1.0, torch.device("cpu"), args, None, None)
    assert all(torch.isfinite(torch.tensor(v)) for v in r1)
    assert r1 == r2


def test_make_val_indices_stratified():
    import numpy as np
    from metazoangpn.training.train_mlm import make_val_indices

    # mimics make_mixed_store.py: all CNE (0) followed by all exon (1)
    domain = np.array([0] * 100 + [1] * 40)
    idx = make_val_indices(domain, max_samples=20, seed=0)
    assert len(idx) == 20
    assert (domain[idx] == 0).sum() == 10
    assert (domain[idx] == 1).sum() == 10


def test_sample_species_indices_farthest_point():
    from metazoangpn.training.train_mlm import sample_species_indices

    # 3 tight distant clusters: [0..4], [5..7], [8]
    dist = torch.full((9, 9), 1.0)
    for grp in (range(0, 5), range(5, 8), (8,)):
        for i in grp:
            for j in grp:
                dist[i, j] = 0.01 if i != j else 0.0
    g = torch.Generator().manual_seed(7)
    hits = 0
    for _ in range(30):
        idx = sample_species_indices(9, 3, clades=None, generator=g, pairwise_cpu=dist)
        assert idx.shape == (3,)
        assert idx.unique().numel() == 3
        c0 = int((idx < 5).any())
        c1 = int(((idx >= 5) & (idx < 8)).any())
        c2 = int((idx == 8).any())
        if c0 + c1 + c2 == 3:
            hits += 1
    assert hits >= 28


def test_dist_scale_physical_invariance_and_resolve(tmp_path):
    import json
    from metazoangpn.models.axial import ColumnAttention, DEFAULT_DIST_SCALE, resolve_dist_scale

    assert DEFAULT_DIST_SCALE == 1.0
    torch.manual_seed(0)
    attn = ColumnAttention(16, 4).eval()
    x = torch.randn(1, 4, 3, 16)
    present = torch.ones(1, 3, dtype=torch.bool)
    # Same evolutionary distance (0.1) between species 0 and 1, embedded in a shallow
    # clade (max=0.15) vs a deep clade (max=2.5). With a fixed global dist_scale,
    # the bias logit between species 0 and 1 must be identical.
    d_shallow = torch.tensor([[[0.0, 0.1, 0.15], [0.1, 0.0, 0.15], [0.15, 0.15, 0.0]]])
    d_deep = torch.tensor([[[0.0, 0.1, 2.50], [0.1, 0.0, 2.50], [2.50, 2.50, 0.0]]])
    with torch.no_grad():
        for d_mat in (d_shallow, d_deep):
            d_norm = d_mat / DEFAULT_DIST_SCALE
            feats = torch.stack([d_norm, d_norm**2, torch.log1p(d_norm * 10.0)], dim=-1)
            bias = attn.bias_mlp(feats)
            if d_mat is d_shallow:
                b01_shallow = bias[0, 0, 1]
            else:
                b01_deep = bias[0, 0, 1]
    assert torch.allclose(b01_shallow, b01_deep)
    assert attn(x, d_shallow, present, dist_scale=DEFAULT_DIST_SCALE).shape == x.shape

    ckpt_dir = tmp_path / "run"
    ckpt_dir.mkdir()
    ckpt = ckpt_dir / "model.pt"
    ckpt.write_text("")
    assert resolve_dist_scale(ckpt, None) is None
    (ckpt_dir / "config.json").write_text(json.dumps({"dist_scale": 1.8356}))
    assert resolve_dist_scale(ckpt, None) == 1.8356
    assert resolve_dist_scale(ckpt, 1.0) == 1.0

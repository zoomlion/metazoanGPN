"""Hybrid column / token / phylogenetic-neighbour masking for the Axial MLM.

Three masking mechanisms:

* ``full_col_prob``  - whole alignment columns (every species at that position),
  which forces within-sequence inference;
* ``block_prob``     - phylogenetic neighbour blocks: the anchor species plus its
  ``k`` nearest relatives at that position are masked together, so the model
  cannot copy the answer from a close relative;
* ``clade_prob``     - whole clades masked together (clades derived from the
  measured within-panel identity, so a masked base can never be copied from a
  near-identical relative);
* ``token_prob``     - independent per-species tokens (set to 0 when clade
  masking is enabled, so the masking budget stays the same).
"""

from __future__ import annotations

import math

import torch

from metazoangpn.models.axial import GAP, MASK_ID


def make_masks(
    tokens: torch.Tensor,
    full_col_prob: float,
    token_prob: float,
    neighbors: torch.Tensor | None = None,
    block_prob: float = 0.0,
    clades: torch.Tensor | None = None,
    clade_prob: float = 0.0,
    clade_keep1_prob: float = 0.0,
    clade_weight: bool = False,
    col_weight: bool = False,
    col_exp: float = 3.0,
    col_floor: float = 0.1,
    col_cov_k: float = 4.0,
):
    """tokens (B, L, N) -> masked tokens, labels, weights, present."""
    batch, length, n_species = tokens.shape
    device = tokens.device
    present = (tokens != GAP).any(dim=1)  # (B, N)

    full_cols = torch.rand((batch, length), device=device) < full_col_prob
    full_cols &= (tokens != GAP).any(dim=2)  # columns with at least one base
    masked = full_cols[:, :, None].expand(batch, length, n_species).clone()

    if neighbors is not None and block_prob > 0.0:
        # pick one anchor species per (window, position) among those present,
        # then mask the anchor together with its k nearest relatives
        probs = present.float() + 1e-6
        anchor = torch.multinomial(probs, num_samples=length, replacement=True)  # (B, L)
        nearest = neighbors.to(device)[anchor]  # (B, L, k)
        chosen = torch.rand((batch, length), device=device) < block_prob
        block = torch.zeros((batch, length, n_species), dtype=torch.bool, device=device)
        block.scatter_(2, anchor[:, :, None], True)
        block.scatter_(2, nearest, True)
        block &= chosen[:, :, None]
        block &= present[:, None, :]
        masked |= block

    if clades is not None and clade_prob > 0.0:
        # clades: (C, N) bool; every selected clade is masked whole at a column
        clade_mask = torch.zeros((batch, length, n_species), dtype=torch.bool, device=device)
        for idx in range(clades.shape[0]):
            members = clades[idx].to(device).view(1, 1, -1)
            selected = torch.rand((batch, length), device=device) < clade_prob
            clade_mask |= selected[:, :, None] & members
        clade_mask &= present[:, None, :] & (tokens != GAP)
        masked |= clade_mask

    if clades is not None and clade_keep1_prob > 0.0:
        # leave exactly one member of a clade visible; the rest must be inferred
        # from the other lineages (no copying, no species deleted)
        for idx in range(clades.shape[0]):
            members = clades[idx].to(device)
            members_idx = torch.nonzero(members, as_tuple=False).flatten()
            size = int(members_idx.numel())
            if size < 2:
                continue
            trigger = torch.rand((batch, length), device=device) < clade_keep1_prob
            pick = members_idx[torch.randint(0, size, (batch, length), device=device)]
            keep = torch.zeros((batch, length, n_species), dtype=torch.bool, device=device)
            keep.scatter_(2, pick[:, :, None], True)
            block = trigger[:, :, None] & members.view(1, 1, -1) & (~keep)
            block &= present[:, None, :] & (tokens != GAP)
            masked |= block

    token_draw = torch.rand((batch, length, n_species), device=device) < token_prob
    masked |= token_draw & (~full_cols[:, :, None]) & (tokens != GAP) & (~masked)
    masked &= tokens != GAP

    # ensure at least one masked token per example
    empty = ~masked.any(dim=(1, 2))
    if empty.any():
        flat = tokens.reshape(batch, -1)
        for row in torch.nonzero(empty, as_tuple=False).flatten().tolist():
            valid = torch.nonzero(flat[row] != GAP, as_tuple=False).flatten()
            if len(valid):
                flat_masked = masked[row].reshape(-1)
                flat_masked[valid[0]] = True

    labels = tokens.clone()
    labels[~masked] = -100
    inputs = tokens.clone()
    inputs[masked] = MASK_ID

    # ---- column conservation weight ------------------------------------
    # H is the normalised base entropy of a column over the species that have a
    # base there (0 = fully conserved).  Conserved columns carry the sparse
    # functional signal (splice sites, core TFBS, codon positions 1-2), so they
    # get a larger share of the loss, while high-entropy intronic flanks are
    # pushed down.  Computed from the clean inputs, no annotation involved.
    w_col = None
    if col_weight:
        counts = torch.stack([(tokens == b).float().sum(dim=2) for b in range(1, 5)], dim=-1)
        n_base = counts.sum(dim=-1)                       # (B, L)
        p = counts / n_base.clamp(min=1).unsqueeze(-1)
        entropy = -(p.clamp(min=1e-9).log() * p).sum(dim=-1) / math.log(4.0)
        # Entropy from few species is noisy, so trust it in proportion to the
        # number of lineages that actually have a base here: n/(n+k) -> 0.83 at
        # n=19, 0.67 at n=8, 0.43 at n=3.  Sparse columns are damped, not zeroed
        # and not promoted to full weight (which is what a hard gate would do).
        confidence = n_base / (n_base + col_cov_k)
        w_col = col_floor + (1.0 - entropy).clamp(min=0).pow(col_exp) * confidence

    # ---- loss weights -------------------------------------------------
    # Without clade weighting each present species carries 1/S of the window.
    # With clade weighting the *window* carries unit mass, split evenly across
    # the clades that are actually present, and evenly inside each clade:
    #
    #     w_s = 1/C_w * 1/n_{c,w}      =>  sum_s w_s == 1 per window
    #
    # C_w is the number of clades present in this window and n_{c,w} the number
    # of present species of clade c in this window (both window-local, so a
    # clade with one aligned species is not penalised).
    if clades is not None and clade_weight:
        present_f = present.float()                       # (B, N)
        clade_f = clades.to(device).float()               # (C, N)
        counts = present_f @ clade_f.T                    # (B, C)
        has = (counts > 0).float()                        # (B, C)
        c_w = has.sum(dim=1, keepdim=True).clamp(min=1)   # (B, 1)
        per_species = ((has / counts.clamp(min=1)) @ clade_f) * present_f  # (B, N)
        weight = (1.0 / c_w)[:, :, None] * per_species[:, None, :] * masked.float()
    else:
        counts = present.sum(dim=1).clamp(min=1).float()  # (B,)
        weight = (1.0 / counts)[:, None, None] * masked.float()
    if w_col is not None:
        weight = weight * w_col[:, :, None]
    return inputs, labels, weight, present

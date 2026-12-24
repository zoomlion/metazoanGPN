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
import torch.nn.functional as F

from metazoangpn.models.axial import GAP, MASK_ID, build_deadzone_mask


def sample_micro_spans(
    has_base: torch.Tensor,
    span_prob: float,
    span_min: int = 3,
    span_max: int = 4,
) -> torch.Tensor:
    """Sample contiguous full-column micro-spans ``(B, L)`` on pure GPU.

    Draws start positions independently for each length in ``[span_min, span_max]``
    with probability ``span_prob / (span_max - span_min + 1)`` and dilates them
    rightward via ``F.conv1d`` (static-shape safe, zero Python row loops).
    """
    batch, length = has_base.shape
    device = has_base.device
    out = torch.zeros((batch, length), dtype=torch.bool, device=device)
    if span_prob <= 0.0:
        return out
    s_min = max(1, int(span_min))
    s_max = max(s_min, int(span_max))
    n_lens = s_max - s_min + 1
    p_each = float(span_prob) / float(n_lens)
    for k in range(s_min, s_max + 1):
        starts = (torch.rand((batch, length), device=device) < p_each) & has_base
        if k == 1:
            out |= starts
            continue
        kernel = torch.ones((1, 1, k), dtype=torch.float32, device=device)
        # Left-aligned dilation: a start at t activates [t, t + k - 1].
        padded = F.pad(starts.to(torch.float32).unsqueeze(1), (k - 1, 0))
        dilated = F.conv1d(padded, kernel).squeeze(1) > 0
        out |= dilated & has_base
    return out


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
    pairwise: torch.Tensor | None = None,
    deadzone_tau: float = 0.0,
    span_prob: float = 0.0,
    span_min: int = 3,
    span_max: int = 4,
):
    """tokens (B, L, N) -> masked tokens, labels, weights, present."""
    batch, length, n_species = tokens.shape
    device = tokens.device
    present = (tokens != GAP).any(dim=1)  # (B, N)

    has_base = (tokens != GAP).any(dim=2)  # columns with at least one base
    full_cols = (torch.rand((batch, length), device=device) < full_col_prob) & has_base
    if span_prob > 0.0:
        full_cols |= sample_micro_spans(has_base, span_prob, span_min=span_min, span_max=span_max)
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

    if pairwise is not None and deadzone_tau != 0.0:
        # Cluster-degree-normalized random triggering keeps per-species horizontal
        # masking rate near ``token_prob`` instead of inflating to 1-(1-p)^deg,
        # while synchronously masking all close relatives (incl. self) in loss.
        eye = torch.eye(n_species, dtype=torch.bool, device=device).unsqueeze(0)
        dz_allowed = build_deadzone_mask(pairwise.to(device), deadzone_tau, present=present)
        pres_pair = present[:, :, None] & present[:, None, :]
        sisters_self = ((~dz_allowed) & pres_pair) | eye  # (B, N, N)
        # In-degree counts how many trigger species can mask species j.
        deg = (sisters_self & pres_pair).float().sum(dim=1).clamp(min=1.0)  # (B, N)
        trig_prob = (token_prob / deg)[:, None, :]
        trigger = (torch.rand((batch, length, n_species), device=device) < trig_prob) & present[:, None, :]
        token_draw = torch.bmm(trigger.float(), sisters_self.float()) > 0
        # Also expand any prior block/clade masks onto deadzone sisters so no 2-hop leak survives.
        prior_hit = torch.bmm(masked.float(), sisters_self.float()) > 0
        masked |= prior_hit & (tokens != GAP)
    else:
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


def make_clean_query_masks(
    tokens: torch.Tensor,
    pairwise: torch.Tensor,
    query_k: int = 4,
    token_prob: float = 0.15,
    min_dist: float = 0.05,
    full_col_prob: float = 0.0,
    col_weight: bool = False,
    col_exp: float = 3.0,
    col_floor: float = 0.1,
    col_cov_k: float = 4.0,
    deadzone_tau: float = 0.0,
    span_prob: float = 0.0,
    span_min: int = 3,
    span_max: int = 4,
):
    """Clean-context multi-far-query masking aligned with VEP inference.

    Selects up to ``query_k`` mutually distant query species via farthest-point
    selection on ``pairwise``.  For each masked position on a query species ``q``,
    any close relative ``s`` with ``pairwise[q, s] < min_dist`` is also masked at
    the same column to block trivial sister-copying shortcuts on shallow trees
    (e.g. ``Mammalia50``), while all distant species remain 100% unmasked as
    clean context.  Loss is computed strictly on the selected query species.
    """
    batch, length, n_species = tokens.shape
    device = tokens.device
    present = (tokens != GAP).any(dim=1)  # (B, N)
    pw = pairwise.to(device)

    eff_min_dist = max(float(min_dist), float(deadzone_tau)) if deadzone_tau > 0.0 else float(min_dist)
    k_eff = max(1, min(int(query_k), n_species))
    any_present = present.any(dim=0)  # (N,) bool: ignore all-gap / padded species rows
    has_any = any_present.any()
    dz_mat = (
        build_deadzone_mask(pw, deadzone_tau, present=any_present.unsqueeze(0))[0]
        if deadzone_tau < 0.0
        else None
    )
    # Pure-GPU farthest-point anchor selection (zero .item()/float() host syncs).
    safe_first = torch.where(has_any, any_present.float(), torch.ones(n_species, device=device))
    first_t = torch.multinomial(safe_first, 1).squeeze(0)
    used = F.one_hot(first_t, num_classes=n_species).bool()
    min_d = pw[:, first_t].clamp(min=0.0)
    outside_dz = dz_mat[first_t] if dz_mat is not None else torch.ones(n_species, dtype=torch.bool, device=device)
    q_list = [first_t]
    valid_list = [has_any]
    for _ in range(1, k_eff):
        eligible = (~used) & (min_d >= eff_min_dist) & any_present & outside_dz
        raw_w = torch.where(eligible, min_d.pow(2), torch.zeros_like(min_d))
        has_elig = raw_w.sum() > 1e-12
        safe_w = torch.where(has_elig, raw_w, torch.ones_like(raw_w))
        pick_t = torch.multinomial(safe_w, 1).squeeze(0)
        q_list.append(pick_t)
        valid_list.append(has_elig)
        pick_oh = F.one_hot(pick_t, num_classes=n_species).bool()
        used = used | (pick_oh & has_elig)
        min_d = torch.where(has_elig, torch.minimum(min_d, pw[:, pick_t].clamp(min=0.0)), min_d)
        if dz_mat is not None:
            outside_dz = torch.where(has_elig, outside_dz & dz_mat[pick_t], outside_dz)

    q_idx = torch.stack(q_list, dim=0)  # (k_eff,)
    q_keep = torch.stack(valid_list, dim=0)  # (k_eff,) bool
    q_valid = (tokens[:, :, q_idx] != GAP) & q_keep[None, None, :]  # (B, L, k_eff)
    q_mask = (torch.rand((batch, length, k_eff), device=device) < token_prob) & q_valid

    full_cols = None
    if full_col_prob > 0.0 or span_prob > 0.0:
        has_base = (tokens != GAP).any(dim=2)
        full_cols = (torch.rand((batch, length), device=device) < full_col_prob) & has_base
        if span_prob > 0.0:
            full_cols |= sample_micro_spans(has_base, span_prob, span_min=span_min, span_max=span_max)
        q_mask |= full_cols[:, :, None] & q_valid

    # Loss mask: only the selected query species positions (scatter_add avoids duplicate-index overwrite).
    idx_exp = q_idx.view(1, 1, k_eff).expand(batch, length, k_eff)
    loss_mask = torch.zeros((batch, length, n_species), dtype=torch.int32, device=device)
    loss_mask.scatter_add_(2, idx_exp, q_mask.to(torch.int32))
    loss_mask = loss_mask > 0

    # Input mask: also mask close relatives (inside deadzone tau_i or < min_dist)
    # at the same columns so the model cannot copy answers from a near-identical sister.
    input_mask = loss_mask.clone()
    if deadzone_tau != 0.0:
        dz_allowed = build_deadzone_mask(pw, deadzone_tau, present=present)  # (B, N, N)
        sisters = (~dz_allowed)[:, q_idx, :]  # (B, len(chosen), N)
        sister_hit = torch.bmm(q_mask.float(), sisters.float()) > 0
        input_mask |= sister_hit & (tokens != GAP)
    elif min_dist > 0.0:
        # sisters: (len(chosen), N) bool
        sisters = pw[q_idx] < min_dist
        sister_hit = (q_mask.float() @ sisters.float()) > 0
        input_mask |= sister_hit & (tokens != GAP)
    if full_cols is not None:
        input_mask |= full_cols[:, :, None] & (tokens != GAP)

    # Guarantee at least one supervised token per example
    empty = ~loss_mask.any(dim=(1, 2))
    if empty.any():
        flat = tokens.reshape(batch, -1)
        for row in torch.nonzero(empty, as_tuple=False).flatten().tolist():
            valid = torch.nonzero(flat[row] != GAP, as_tuple=False).flatten()
            if len(valid):
                loss_mask[row].reshape(-1)[valid[0]] = True
                input_mask[row].reshape(-1)[valid[0]] = True

    labels = tokens.clone()
    labels[~loss_mask] = -100
    inputs = tokens.clone()
    inputs[input_mask] = MASK_ID

    q_present = loss_mask.any(dim=1).sum(dim=1).clamp(min=1).float()  # (B,)
    weight = (1.0 / q_present)[:, None, None] * loss_mask.float()
    if col_weight:
        counts = torch.stack([(tokens == b).float().sum(dim=2) for b in range(1, 5)], dim=-1)
        n_base = counts.sum(dim=-1)
        p = counts / n_base.clamp(min=1).unsqueeze(-1)
        entropy = -(p.clamp(min=1e-9).log() * p).sum(dim=-1) / math.log(4.0)
        confidence = n_base / (n_base + col_cov_k)
        w_col = col_floor + (1.0 - entropy).clamp(min=0).pow(col_exp) * confidence
        weight = weight * w_col[:, :, None]
    return inputs, labels, weight, present

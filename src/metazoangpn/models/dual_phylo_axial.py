"""Causally Factorized Dual-Tower PhyloAxial MSA Transformer (``DualTowerPhyloAxial``).

Eliminates early-fusion homology-mismatch artifacts (false off-diagonal Jacobian coupling
between unrelated conserved loci under ``BASE_PERM`` gibberish controls) by enforcing a
strict mathematical information boundary between two independent ~16-18M towers:

  - **Tower 1 (Target DNA Syntax Tower, ``h_seq``)**:
    Sees ONLY the target species' own 128-bp ungapped DNA sequence (``target_ids``),
    species-level genomic stats (``target_stats``), and the base-agnostic outgroup
    evolutionary rate map ``rate_ctx = [rate_post(K), log_l_tree(1)]`` (ZERO outgroup
    A/C/G/T base identities, ZERO ``log_p4_feat``, ZERO ``self_agree``/``flank_agree``).
    Because Tower 1 never observes outgroup bases, it cannot construct a
    ``1[target[i] != outgroup[i]]`` mismatch alarm and must learn genuine cis-regulatory
    and coding DNA syntax (codons, splicing, TATA, CRE<->TATA, TATA<->ATG, N=1).

  - **Tower 2 (Outgroup Co-Evolution Tower, ``h_evo``)**:
    Sees ONLY the ``N`` outgroup species (own clade 100% masked) and the phylogenetic
    tree (``phylo_pack``, ``clade_dist``), with ZERO ``target_ids``, ZERO ``tc_local``,
    and ZERO ``tc_flank``. Runs ``SourceLocalEncoder -> VectorizedCladePool ->
    CladeRowBlocks -> EvoAxialBlocks`` (FlashAttention-2 over alignment columns +
    pure phylogenetic-distance ``CladeCrossAttention``) plus context-adaptive
    ``beta(h_evo) * z_fels``.

  - **Strictly Additive Late Fusion**:
    ``logits_total(t, j) = logits_evo(t, j) + logits_seq(t, j)``
    Guarantees by construction that ``d(logits_evo) / d(target_ids) == 0`` bit-for-bit,
    stays 100% reference-free and species-permutation equivariant across arbitrary ``N``
    and tree topologies, and accelerates dense Jacobian / mutagenesis scans 4-6x via
    static ``encode_source_context()`` caching of ``logits_evo``.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from metazoangpn.models.axial import GAP, MASK_ID, VOCAB, SwiGLU
from metazoangpn.models.clade_axial import (
    DEFAULT_DIST_SCALE,
    DEFAULT_FELS_RATES,
    CladeKVBank,
    CladeRowBlock,
    ContinuousFIREBias,
    DepthwiseGatedConvBlock,
    NeutralLocalHead,
    RMSNorm,
    SourceLocalEncoder,
    TargetRowAttention,
    VectorizedCladePool,
    apply_ungapped_conv_blocks,
    build_row_key_mask,
    compute_clade_base_summary,
    compute_ungapped_perm,
    hollow_ungapped_flank_sum,
)
from metazoangpn.phylo.felsenstein import (
    felsenstein_for_targets,
    felsenstein_inside_outside,
    felsenstein_single_leaf,
    gather_target_felsenstein,
)


class TargetRowBlock(nn.Module):
    """Pure horizontal DNA syntax block (Multi-Scale RoPE RowAttention + SwiGLU, NO CrossAttn)."""

    def __init__(
        self,
        dim: int,
        heads: int,
        ffn: int,
        *,
        layer_idx: int = 0,
        multiscale_rope: bool = True,
        row_gate: bool = True,
        value_residual: bool = True,
    ) -> None:
        super().__init__()
        self.row_norm = nn.LayerNorm(dim)
        self.row_attn = TargetRowAttention(
            dim, heads, layer_idx=layer_idx, multiscale_rope=multiscale_rope,
            row_gate=row_gate, value_residual=value_residual,
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, ffn)

    def forward(
        self,
        x_btld: torch.Tensor,  # (B, T, L, D)
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        row_key_mask: torch.Tensor | None,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, l, d = x_btld.shape
        row_delta, v0_next = self.row_attn(
            self.row_norm(x_btld).reshape(b * t, l, d),
            cos=cos, sin=sin, key_mask=row_key_mask, v0=v0,
        )
        x_btld = x_btld + row_delta.view(b, t, l, d)
        x_btld = x_btld + self.ffn(self.ffn_norm(x_btld))
        return x_btld, v0_next


class PurePhyloCrossAttention(nn.Module):
    """Target-free Clade Cross-Attention conditioned strictly on outgroup phylogeny (ZERO target_ids!).

    - Legacy (``in_extra=0``, ``use_gap_bias=False``): tree distances ``tc_dist`` only (v8 / v8.1 / v8.2).
    - v8.3 (``in_extra=2``, ``use_gap_bias=True``): appends strictly outgroup-only per-clade quality
      ``[clade_win_cov(c), clade_outgroup_agree(t, c)]`` plus a learnable per-head gap bias so every
      layer down-weights fragmented/paralogous outgroups and distinguishes aligned bases from indels
      while preserving ``d(h_evo)/d(target_ids) == 0`` bit-for-bit.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        cross_heads: int | None = None,
        diff_cross: bool = True,
        fire_mode: str = "log",
        in_extra: int = 0,
        use_gap_bias: bool = False,
    ) -> None:
        super().__init__()
        self.head_dim = dim // int(heads)
        self.cross_heads = int(cross_heads) if cross_heads is not None else int(heads)
        self.inner_dim = self.cross_heads * self.head_dim
        self.diff_cross = bool(diff_cross)
        self.q_heads = (2 * self.cross_heads) if self.diff_cross else self.cross_heads
        self.q_dim = self.q_heads * self.head_dim
        self.scale = self.head_dim ** -0.5
        self.in_extra = int(in_extra)
        self.use_gap_bias = bool(use_gap_bias)

        lam_dim = self.cross_heads if self.diff_cross else 0
        self.qlg_proj = nn.Linear(dim, self.q_dim + lam_dim + self.inner_dim)
        with torch.no_grad():
            if self.diff_cross:
                self.qlg_proj.weight[self.q_dim : self.q_dim + lam_dim].zero_()
                self.qlg_proj.bias[self.q_dim : self.q_dim + lam_dim].fill_(-1.2)
            self.qlg_proj.weight[self.q_dim + lam_dim :].zero_()
            self.qlg_proj.bias[self.q_dim + lam_dim :].fill_(1.0)

        self.q_norm = RMSNorm(self.head_dim)
        self.fire_bias = ContinuousFIREBias(
            in_extra=self.in_extra, heads=self.q_heads, hidden=48, fire_mode=fire_mode,
        )
        if self.use_gap_bias:
            self.gap_bias_w = nn.Parameter(torch.zeros(self.q_heads))
        else:
            self.gap_bias_w = None
        self.out = nn.Linear(self.inner_dim, dim)

    def forward(
        self,
        x_btld: torch.Tensor,            # (B, T, L, D_evo)
        k_blhcd: torch.Tensor,           # (B, L, h, C, dh)
        v_blhcd: torch.Tensor,           # (B, L, h, C, dh)
        tc_dist: torch.Tensor,           # (B, T, C)
        cross_mask_bias: torch.Tensor,   # (B, 1, 1, T, C) additive (0 or -inf)
        has_any_key: torch.Tensor,       # (B, 1, T, 1)
        dist_scale: float = DEFAULT_DIST_SCALE,
        *,
        precomp_d: torch.Tensor | None = None,
        precomp_log3: torch.Tensor | None = None,
        tc_extra: torch.Tensor | None = None,        # optional (B, T, C, in_extra) outgroup-only quality
        clade_is_gap: torch.Tensor | None = None,    # optional (B, L, C) float 1.0 where clade is GAP at col l
    ) -> torch.Tensor:
        b, t, l, _ = x_btld.shape
        c = k_blhcd.shape[3]
        h = self.cross_heads
        dh = self.head_dim
        extra_in = tc_extra if self.in_extra > 0 else None

        if self.diff_cross:
            q_raw, lam_raw, gate_raw = self.qlg_proj(x_btld).split([self.q_dim, h, self.inner_dim], dim=-1)
            q_normed = self.q_norm(q_raw.view(b, t, l, h, 2, dh))
            bias = self.fire_bias(
                tc_dist, extra=extra_in, dist_scale=dist_scale,
                precomp_d=precomp_d, precomp_log3=precomp_log3,
            ).view(b, t, c, h, 2).permute(0, 3, 4, 1, 2)[:, None]  # (B, 1, h, 2, T, C)
            q = q_normed.permute(0, 2, 3, 4, 1, 5).reshape(b, l, h, 2 * t, dh)
            scores = (torch.matmul(q, k_blhcd.transpose(-1, -2)) * self.scale).view(b, l, h, 2, t, c)
            scores = scores + bias.to(scores.dtype) + cross_mask_bias.to(scores.dtype).unsqueeze(3)
            if self.gap_bias_w is not None and clade_is_gap is not None:
                gb = clade_is_gap.to(scores.dtype)[:, :, None, None, None, :] * self.gap_bias_w.to(scores.dtype).view(1, 1, h, 2, 1, 1)
                scores = scores + gb
            scores = scores.reshape(b, l, h, 2 * t, c)
            attn = torch.softmax(scores.float(), dim=-1).to(v_blhcd.dtype)
            out_pair = torch.matmul(attn, v_blhcd).view(b, l, h, 2, t, dh)
            lam = torch.sigmoid(lam_raw).permute(0, 2, 3, 1).unsqueeze(-1).to(out_pair.dtype)
            out = out_pair[:, :, :, 0] - lam * out_pair[:, :, :, 1]
        else:
            q_raw, gate_raw = self.qlg_proj(x_btld).split([self.q_dim, self.inner_dim], dim=-1)
            q_normed = self.q_norm(q_raw.view(b, t, l, h, dh))
            bias = self.fire_bias(
                tc_dist, extra=extra_in, dist_scale=dist_scale,
                precomp_d=precomp_d, precomp_log3=precomp_log3,
            ).permute(0, 3, 1, 2)[:, None]
            q = q_normed.permute(0, 2, 3, 1, 4)
            scores = torch.matmul(q, k_blhcd.transpose(-1, -2)) * self.scale
            scores = scores + bias.to(scores.dtype) + cross_mask_bias.to(scores.dtype)
            if self.gap_bias_w is not None and clade_is_gap is not None:
                gb = clade_is_gap.to(scores.dtype)[:, :, None, None, :] * self.gap_bias_w.to(scores.dtype).view(1, 1, h, 1, 1)
                scores = scores + gb
            attn = torch.softmax(scores.float(), dim=-1).to(v_blhcd.dtype)
            out = torch.matmul(attn, v_blhcd)

        out = out.permute(0, 3, 1, 2, 4).reshape(b, t, l, self.inner_dim)
        out = out * torch.sigmoid(gate_raw)
        return self.out(out) * has_any_key.permute(0, 2, 1, 3).to(out.dtype)


class EvoAxialBlock(nn.Module):
    """Outgroup-only 2D Axial block (FlashAttention-2 RowAttn + PurePhyloCrossAttention + SwiGLU)."""

    def __init__(
        self,
        dim: int,
        heads: int,
        ffn: int,
        *,
        layer_idx: int = 0,
        cross_heads: int | None = None,
        multiscale_rope: bool = True,
        row_gate: bool = True,
        value_residual: bool = True,
        diff_cross: bool = True,
        fire_mode: str = "log",
        cross_in_extra: int = 0,
        cross_gap_bias: bool = False,
    ) -> None:
        super().__init__()
        self.row_norm = nn.LayerNorm(dim)
        self.row_attn = TargetRowAttention(
            dim, heads, layer_idx=layer_idx, multiscale_rope=multiscale_rope,
            row_gate=row_gate, value_residual=value_residual,
        )
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attn = PurePhyloCrossAttention(
            dim, heads, cross_heads=cross_heads, diff_cross=diff_cross, fire_mode=fire_mode,
            in_extra=cross_in_extra, use_gap_bias=cross_gap_bias,
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, ffn)

    def forward(
        self,
        x_btld: torch.Tensor,
        k_blhcd: torch.Tensor,
        v_blhcd: torch.Tensor,
        tc_dist: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cross_mask_bias: torch.Tensor,
        has_any_key: torch.Tensor,
        v0: torch.Tensor | None = None,
        dist_scale: float = DEFAULT_DIST_SCALE,
        precomp_d: torch.Tensor | None = None,
        precomp_log3: torch.Tensor | None = None,
        tc_extra: torch.Tensor | None = None,
        clade_is_gap: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, l, d = x_btld.shape
        # Always gap-free (row_key_mask=None) -> unlocks hardware FlashAttention-2 even in training!
        row_delta, v0_next = self.row_attn(
            self.row_norm(x_btld).reshape(b * t, l, d),
            cos=cos, sin=sin, key_mask=None, v0=v0,
        )
        x_btld = x_btld + row_delta.view(b, t, l, d)
        x_btld = x_btld + self.cross_attn(
            self.cross_norm(x_btld),
            k_blhcd, v_blhcd, tc_dist,
            cross_mask_bias=cross_mask_bias, has_any_key=has_any_key,
            dist_scale=dist_scale, precomp_d=precomp_d, precomp_log3=precomp_log3,
            tc_extra=tc_extra, clade_is_gap=clade_is_gap,
        )
        x_btld = x_btld + self.ffn(self.ffn_norm(x_btld))
        return x_btld, v0_next


@torch.no_grad()
def build_outgroup_felsenstein_features(
    source_ids: torch.Tensor | None,   # (B, L, N)
    target_species: torch.Tensor,      # (B, T)
    phylo_pack: dict[str, object],
    *,
    clade_id: torch.Tensor | None = None,
    clade_onehot: torch.Tensor | None = None,
    clade_dist: torch.Tensor | None = None,
    dist_scale: float = DEFAULT_DIST_SCALE,
    is_identity_clade: bool = False,
    msa_drop_mask: torch.Tensor | None = None,
    evo_ctx_drop_mask: torch.Tensor | None = None,
    cached_fels: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    b_target: int | None = None,
    rich_evo_ctx: bool = False,
    return_logL_rel: bool = False,
) -> tuple:
    """Compute strictly target-free Felsenstein tensors for Tower 1 (rate map) and Tower 2 (outgroup evo).

    Returns:
      - ``evo_ctx``: ``(B, T, L, K+5)`` (legacy 13 dims) or ``(B, T, L, K+12)`` (v8.3 20 dims when
        ``rich_evo_ctx=True``: appends ``[tree_cov, rel_cov, log_max_d_obs, ent_shal, ent_deep,
        agree_sd, log_cov_deep]``, all 100% outgroup-only, gap-insertion & outgroup-addition invariant).
      - ``rate_ctx_9``: ``(B, T, L, K+1)`` = ``[rate_post(K), log_l_tree(1)]`` (Tower 1 ONLY, base-agnostic!)
      - ``z_fels``:     ``(B, L, T, 4)`` zero-mean ACGT log-odds residual (uniform 1/K rate prior)
      - ``m_obs``:      ``(B, L, T, 1)`` float32 mask (1 when outgroup obs present and not dropped)
      - ``fels_lrt``:   ``(B, L, T)`` outgroup-only LRT for loss weighting (retained even under drop)
      - ``p4_fels``:    ``(B, L, T, 4)`` float32 Felsenstein posterior
      - (optional if ``return_logL_rel=True``) ``logL_rel``: ``(B, L, T, K, 4)`` float32 stabilized
        per-rate Felsenstein log-likelihoods for ``PhyloBayes`` contextual rate prior marginalization.
    """
    if cached_fels is not None:
        logL_t, len_t, obs_t = cached_fels
    else:
        assert source_ids is not None
        logL_t, len_t, obs_t = felsenstein_for_targets(
            source_ids, target_species, phylo_pack, clade_id=clade_id, msa_drop_mask=None,
        )

    b = int(b_target) if b_target is not None else int(logL_t.shape[0])
    device = logL_t.device
    k_rates = int(logL_t.shape[3])

    logL_rel = (logL_t - logL_t.amax(dim=(-2, -1), keepdim=True)).clamp(min=-35.0, max=0.0)
    logL_mix = torch.logsumexp(logL_t, dim=3) - math.log(float(k_rates))  # (B_src, L, T, 4)
    log_p4 = F.log_softmax(logL_mix, dim=-1)
    p4_fels = torch.exp(log_p4)                                           # (B_src, L, T, 4)
    log_p4_feat = log_p4.clamp(min=-15.0, max=0.0) / 10.0
    log_p4_res = log_p4.clamp(min=-25.0, max=0.0)
    z_fels = log_p4_res - log_p4_res.mean(dim=-1, keepdim=True)           # (B_src, L, T, 4)

    site_logL_k = torch.logsumexp(logL_t, dim=-1) - math.log(4.0)         # (B_src, L, T, K)
    rate_post = F.softmax(site_logL_k, dim=-1)                            # (B_src, L, T, K)
    log_l_tree = torch.log1p(len_t.clamp(min=0.0)).unsqueeze(-1)          # (B_src, L, T, 1)

    r_neut_idx = int(phylo_pack.get("r_neut_idx", max(k_rates - 2, 0)))
    r_neut_idx = max(0, min(r_neut_idx, k_rates - 1))
    fels_lrt = (
        2.0 * (site_logL_k[..., : r_neut_idx + 1].amax(dim=-1) - site_logL_k[..., r_neut_idx])
    ).clamp(min=0.0) * obs_t.to(site_logL_k.dtype)

    extra7: torch.Tensor | None = None
    if rich_evo_ctx:
        assert source_ids is not None and clade_id is not None and clade_onehot is not None and clade_dist is not None
        b_src, l_src, _ = source_ids.shape
        c = clade_onehot.shape[1]
        t_sp_src = target_species[:b_src] if target_species.shape[0] > b_src else target_species
        c_base_prob, c_has_obs = compute_clade_base_summary(
            source_ids, clade_onehot, is_identity_clade=is_identity_clade,
        )  # (B_src, L, 4, C), (B_src, L, C)
        clade_present_s = (c_has_obs.sum(dim=1) > 0.5)  # (B_src, C)
        own_c = F.one_hot(clade_id[t_sp_src], num_classes=c).bool()  # (B_src, T, C)
        allow_f = ((~own_c) & clade_present_s[:, None, :]).to(torch.float32)  # (B_src, T, C)
        allow_bct = allow_f.transpose(1, 2)  # (B_src, C, T)

        # 1. Relative tree-length & clade coverage at column l (gap-insertion & outgroup-addition invariant)
        len_max = len_t.amax(dim=1, keepdim=True).clamp(min=1e-4)
        tree_cov = (len_t / len_max).clamp(0.0, 1.0).unsqueeze(-1) * obs_t.to(torch.float32).unsqueeze(-1)
        if tree_cov.shape[0] == 1 and b_src > 1:
            tree_cov = tree_cov.expand(b_src, -1, -1, -1)
        c_obs_col = torch.matmul(c_has_obs, allow_bct)  # (B_src, L, T)
        c_avail_win = allow_f.sum(dim=-1)[:, None, :].clamp(min=1.0)  # (B_src, 1, T)
        rel_cov = (c_obs_col / c_avail_win).clamp(0.0, 1.0).unsqueeze(-1)

        # 2. Deepest aligned outgroup clade distance at column l
        d_norm = (clade_dist[t_sp_src].float() / float(dist_scale)).clamp(min=0.0)  # (B_src, T, C)
        d_allow = d_norm * allow_f  # (B_src, T, C)
        max_d_obs = (c_has_obs[:, :, None, :] * d_allow[:, None, :, :]).amax(dim=-1, keepdim=True)
        log_max_d_obs = torch.log1p(max_d_obs)

        # 3. Smooth physical-distance shallow (d <= 0.7) vs deep (d > 0.7) conservation split
        w_deep_gate = torch.sigmoid((d_norm - 0.70) / 0.15)
        w_deep = (allow_f * w_deep_gate).transpose(1, 2)         # (B_src, C, T)
        w_shal = (allow_f * (1.0 - w_deep_gate)).transpose(1, 2) # (B_src, C, T)
        c_shal = torch.matmul(c_has_obs, w_shal).unsqueeze(-1)   # (B_src, L, T, 1)
        c_deep = torch.matmul(c_has_obs, w_deep).unsqueeze(-1)   # (B_src, L, T, 1)
        prior_c = 0.10
        p4_shal = (torch.matmul(c_base_prob, w_shal[:, None, :, :]).permute(0, 1, 3, 2) + prior_c) / (c_shal + 4.0 * prior_c)
        p4_deep = (torch.matmul(c_base_prob, w_deep[:, None, :, :]).permute(0, 1, 3, 2) + prior_c) / (c_deep + 4.0 * prior_c)
        ent_shal = -(p4_shal * p4_shal.clamp(min=1e-9).log()).sum(dim=-1, keepdim=True) / math.log(4.0)
        ent_deep = -(p4_deep * p4_deep.clamp(min=1e-9).log()).sum(dim=-1, keepdim=True) / math.log(4.0)
        has_shal = (c_shal > 0.25)
        has_deep = (c_deep > 0.25)
        ent_shal = torch.where(has_shal, ent_shal, torch.ones_like(ent_shal))
        ent_deep = torch.where(has_deep, ent_deep, torch.ones_like(ent_deep))
        agree_sd = torch.where(
            has_shal & has_deep,
            (p4_shal * p4_deep).sum(dim=-1, keepdim=True),
            torch.full_like(ent_shal, 0.25),
        )
        log_cov_deep = torch.log1p(c_deep)
        extra7 = torch.cat([tree_cov, rel_cov, log_max_d_obs, ent_shal, ent_deep, agree_sd, log_cov_deep], dim=-1)

    if log_p4_feat.shape[0] == 1 and b > 1:
        log_p4_feat = log_p4_feat.expand(b, -1, -1, -1)
        p4_fels = p4_fels.expand(b, -1, -1, -1)
        rate_post = rate_post.expand(b, -1, -1, -1)
        log_l_tree = log_l_tree.expand(b, -1, -1, -1)
        obs_t = obs_t.expand(b, -1, -1)
        z_fels = z_fels.expand(b, -1, -1, -1)
        fels_lrt = fels_lrt.expand(b, -1, -1)
        logL_rel = logL_rel.expand(b, -1, -1, -1, -1)
        if extra7 is not None:
            extra7 = extra7.expand(b, -1, -1, -1)

    # Mask Tower 1 rate_ctx ONLY on msa_drop_mask (true N=1 single-sequence mode)
    rate_post_seq = rate_post
    log_l_tree_seq = log_l_tree
    if msa_drop_mask is not None:
        keep_msa = (~msa_drop_mask.to(device=device, dtype=torch.bool))[:, None, None, None]
        rate_post_seq = torch.where(keep_msa, rate_post_seq, torch.full_like(rate_post_seq, 1.0 / float(k_rates)))
        log_l_tree_seq = torch.where(keep_msa, log_l_tree_seq, torch.zeros_like(log_l_tree_seq))

    # Mask Tower 2 evo_ctx + z_fels + logL_rel on (msa_drop_mask | evo_ctx_drop_mask)
    drop_evo: torch.Tensor | None = None
    if msa_drop_mask is not None:
        drop_evo = msa_drop_mask.to(device=device, dtype=torch.bool)
    if evo_ctx_drop_mask is not None:
        ed = evo_ctx_drop_mask.to(device=device, dtype=torch.bool)
        drop_evo = ed if drop_evo is None else (drop_evo | ed)

    m_obs = obs_t.to(torch.float32).unsqueeze(-1)
    if drop_evo is not None:
        keep_e = (~drop_evo)[:, None, None, None]
        log_p4_feat = torch.where(keep_e, log_p4_feat, torch.full_like(log_p4_feat, -math.log(4.0) / 10.0))
        p4_fels = torch.where(keep_e, p4_fels, torch.full_like(p4_fels, 0.25))
        rate_post = torch.where(keep_e, rate_post, torch.full_like(rate_post, 1.0 / float(k_rates)))
        log_l_tree = torch.where(keep_e, log_l_tree, torch.zeros_like(log_l_tree))
        z_fels = torch.where(keep_e, z_fels, torch.zeros_like(z_fels))
        logL_rel = torch.where(keep_e.unsqueeze(-1), logL_rel, torch.zeros_like(logL_rel))
        m_obs = m_obs * keep_e.to(torch.float32)
        if extra7 is not None:
            neut7 = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.25, 0.0], dtype=extra7.dtype, device=device).view(1, 1, 1, 7)
            extra7 = torch.where(keep_e, extra7, neut7.expand_as(extra7))

    if extra7 is not None:
        evo_ctx = torch.cat([log_p4_feat, rate_post, log_l_tree, extra7], dim=-1).permute(0, 2, 1, 3).contiguous()
    else:
        evo_ctx = torch.cat([log_p4_feat, rate_post, log_l_tree], dim=-1).permute(0, 2, 1, 3).contiguous()
    rate_ctx_9 = torch.cat([rate_post_seq, log_l_tree_seq], dim=-1).permute(0, 2, 1, 3).contiguous()
    if return_logL_rel:
        return evo_ctx, rate_ctx_9, z_fels, m_obs, fels_lrt, p4_fels, logL_rel
    return evo_ctx, rate_ctx_9, z_fels, m_obs, fels_lrt, p4_fels


@torch.no_grad()
def compute_outgroup_clade_quality(
    c_base_prob: torch.Tensor,         # (B, L, 4, C) float32
    c_has_obs: torch.Tensor,           # (B, L, C) float32
    allow_tc: torch.Tensor,            # (B, T, C) bool (excludes own_clade, absent clades, msa_drop)
) -> torch.Tensor:
    """Strictly target-free per-clade quality ``(B, T, C, 2)`` = ``[clade_win_cov, clade_outgroup_agree]``.

    Both channels are computed strictly from ``X_{-clade(t) - c}`` (ZERO ``target_ids``, ZERO own-clade
    leak, bit-exact invariant to gap-column insertion and adding unaligned outgroup species).
    """
    b, l, _, c = c_base_prob.shape
    t = allow_tc.shape[1]
    allow_f = allow_tc.to(torch.float32)               # (B, T, C)
    allow_bct = allow_f.transpose(1, 2)                # (B, C, T)

    # 1. Gap-invariant relative window coverage of clade c over active outgroup columns
    out_col_cnt = torch.matmul(c_has_obs, allow_bct)   # (B, L, T)
    active_cols = (out_col_cnt > 0.5).to(torch.float32).sum(dim=1).clamp(min=1.0)  # (B, T)
    c_obs_win = c_has_obs.sum(dim=1)                   # (B, C)
    win_cov = (c_obs_win[:, None, :] / active_cols.unsqueeze(-1)).clamp(0.0, 1.0) * allow_f

    # 2. Exact leave-clade-c-out agreement of clade c with the remaining outgroups
    tot_base = torch.matmul(c_base_prob, allow_bct[:, None, :, :])  # (B, L, 4, T)
    # dot_tc(b, l, t, c) = sum_a tot_base(b,l,a,t) * c_base_prob(b,l,a,c)
    dot_tc = torch.matmul(tot_base.transpose(-1, -2), c_base_prob)  # (B, L, T, C)
    self_dot = (c_base_prob * c_base_prob).sum(dim=2)               # (B, L, C)
    num = (dot_tc - self_dot[:, :, None, :] * allow_f[:, None, :, :]).clamp(min=0.0)
    n_other = (out_col_cnt.unsqueeze(-1) - c_has_obs[:, :, None, :] * allow_f[:, None, :, :]).clamp(min=0.0)
    valid_site = (c_has_obs[:, :, None, :] > 0.5) & (n_other > 0.5) & (allow_tc[:, None, :, :])
    site_agree = torch.where(valid_site, num / n_other.clamp(min=1.0), torch.zeros_like(num))
    n_valid_win = valid_site.to(torch.float32).sum(dim=1)           # (B, T, C)
    agree_raw = site_agree.sum(dim=1) / n_valid_win.clamp(min=1.0)
    clade_agree = torch.where(n_valid_win >= 4.0, agree_raw, torch.full_like(agree_raw, 0.5)) * allow_f
    return torch.stack([win_cov, clade_agree], dim=-1)              # (B, T, C, 2)


@torch.no_grad()
def compute_flank_orthology_quantiles(
    target_ids: torch.Tensor,          # (B, L, T)
    c_base_prob: torch.Tensor,         # (B_src or B, L, 4, C) float32
    c_has_obs: torch.Tensor,           # (B_src or B, L, C) float32
    allow_tc: torch.Tensor,            # (B, T, C) bool
    p4_fels: torch.Tensor,             # (B_src or B, L, T, 4) float32
    m_obs: torch.Tensor,               # (B_src or B, L, T, 1) float32
    *,
    target_mask_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute 2-scalar entropy-weighted per-clade orthology quantiles ``[q90_cid, q50_cid]``: ``(B, L, T, 2)``.

    Weighting each site by outgroup Felsenstein entropy ``w_l = 0.05 + 0.95 * H_norm(p4_fels(l))``
    gives conserved motif bases (``H_norm ~ 0``) negligible weight (``< 0.001`` single-mutation drift on
    ``BASE_PERM`` Jacobians!) while cleanly separating true orthologous non-coding windows (``q90 ~ 0.85``)
    from misaligned/lineage-turned-over false positives (``q90 ~ 0.78``) via flanking nucleotide identity.
    """
    b, l, t = target_ids.shape
    c = c_has_obs.shape[2]
    if c_base_prob.shape[0] == 1 and b > 1:
        c_base_prob = c_base_prob.expand(b, -1, -1, -1)
        c_has_obs = c_has_obs.expand(b, -1, -1)
    if p4_fels.shape[0] == 1 and b > 1:
        p4_fels = p4_fels.expand(b, -1, -1, -1)
    if m_obs.shape[0] == 1 and b > 1:
        m_obs = m_obs.expand(b, -1, -1, -1)
    if allow_tc.shape[0] == 1 and b > 1:
        allow_tc = allow_tc.expand(b, -1, -1)

    m_pos = (target_ids == MASK_ID) if target_mask_pos is None else (target_mask_pos.bool() | (target_ids == MASK_ID))
    obs_b = m_obs.squeeze(-1) > 0.5
    t_valid = (((target_ids >= 1) & (target_ids <= 4)) & (~m_pos) & obs_b).to(torch.float32)  # (B, L, T)

    p4_f = p4_fels.float().clamp(min=1e-4, max=1.0)
    h_norm = (-(p4_f * torch.log(p4_f)).sum(dim=-1) / math.log(4.0)).clamp(0.0, 1.0)  # (B, L, T)
    w_site = t_valid * (0.05 + 0.95 * h_norm)  # (B, L, T) — ~0.05 on conserved motifs, ~0.8 on flanks

    t_oh = F.one_hot(target_ids.clamp(0, 5), num_classes=6)[..., 1:5].to(torch.float32) * w_site.unsqueeze(-1)
    pos_match = torch.matmul(t_oh, c_base_prob)                   # (B, L, T, C)
    pos_ov_w = w_site.unsqueeze(-1) * c_has_obs.unsqueeze(2)      # (B, L, T, C)
    pos_ov_cnt = t_valid.unsqueeze(-1) * c_has_obs.unsqueeze(2)   # (B, L, T, C)

    w_match = pos_match.sum(dim=1)                                # (B, T, C)
    w_ov = pos_ov_w.sum(dim=1)                                    # (B, T, C)
    n_ov = pos_ov_cnt.sum(dim=1)                                  # (B, T, C)
    valid_c = allow_tc & (n_ov >= 8.0) & (w_ov >= 0.5)
    cid = (w_match / w_ov.clamp(min=1e-4)).clamp(0.0, 1.0)

    cid_desc, _ = torch.sort(torch.where(valid_c, cid, torch.full_like(cid, -1.0)), dim=-1, descending=True)
    n_vc = valid_c.sum(dim=-1)  # (B, T)
    has_vc = (n_vc >= 1).to(torch.float32)
    idx90 = (0.10 * (n_vc - 1).clamp(min=0).to(torch.float32)).long().clamp(max=max(c - 1, 0))
    idx50 = (0.50 * (n_vc - 1).clamp(min=0).to(torch.float32)).long().clamp(max=max(c - 1, 0))
    q90 = cid_desc.gather(-1, idx90.unsqueeze(-1)).squeeze(-1).clamp(min=0.0) * has_vc
    q50 = cid_desc.gather(-1, idx50.unsqueeze(-1)).squeeze(-1).clamp(min=0.0) * has_vc
    out_bt2 = torch.stack([q90, q50], dim=-1)                     # (B, T, 2)
    return out_bt2[:, None, :, :].expand(b, l, t, 2).contiguous()


@torch.no_grad()
def compute_deadzoned_orthology_fidelity(
    target_ids: torch.Tensor,          # (B, L, T)
    p4_fels: torch.Tensor,             # (B_src or B, L, T, 4) float32 outgroup Felsenstein posterior
    m_obs: torch.Tensor,               # (B_src or B, L, T, 1) float32 outgroup observation mask
    *,
    target_mask_pos: torch.Tensor | None = None,
    perm_bt: torch.Tensor | None = None,
    ug_valid_bt: torch.Tensor | None = None,
    flank_radius: int = 16,
    target_gap_free: bool = False,
) -> torch.Tensor:
    """Compute evolution-normalized, dead-zoned orthology fidelity ``g_hom: (B, L, T, 2)``.

    Uses leave-one-out ``obs / exp`` Felsenstein agreement ratios across the window
    (``r_win``) and hollow ungapped ``±flank_radius`` (``r_flk``):
      - ``E[r_win] = E[r_flk] = 1.0`` identically across all tree depths & conservation levels.
      - Top-clamped dead-zones (``r_win >= 0.92 -> 1.0``, ``r_flk >= 0.90 -> 1.0``) guarantee
        exact ``0.0`` single-mutation derivative on intact conserved elements (zero Jacobian leak),
        while cleanly attenuating multi-base lineage loss / misalignment (``r < 0.90``).
    """
    b, l, t = target_ids.shape
    bt = b * t
    if p4_fels.shape[0] == 1 and b > 1:
        p4_fels = p4_fels.expand(b, -1, -1, -1)
    if m_obs.shape[0] == 1 and b > 1:
        m_obs = m_obs.expand(b, -1, -1, -1)

    m_pos = (target_ids == MASK_ID) if target_mask_pos is None else target_mask_pos.bool()
    obs_b = m_obs.squeeze(-1) > 0.5
    valid_b = ((target_ids >= 1) & (target_ids <= 4)) & (~m_pos) & obs_b
    valid_f = valid_b.to(torch.float32)

    t_oh = F.one_hot(target_ids.clamp(0, 5), num_classes=6)[..., 1:5].to(torch.float32) * valid_f.unsqueeze(-1)
    p4_f = p4_fels.float()
    obs_sa = (p4_f * t_oh).sum(dim=-1)                        # (B, L, T)
    exp_sa = (p4_f.pow(2).sum(dim=-1)) * valid_f              # (B, L, T)

    # 1. Leave-one-out window-wide ratio
    w_obs = obs_sa.sum(dim=1, keepdim=True) - obs_sa
    w_exp = exp_sa.sum(dim=1, keepdim=True) - exp_sa
    w_cnt = valid_f.sum(dim=1, keepdim=True) - valid_f
    w_ratio = torch.where(w_cnt >= 4.0, w_obs / w_exp.clamp(min=1e-4), torch.ones_like(w_obs))

    # 2. Hollow ungapped ±flank_radius ratio
    if not target_gap_free and (perm_bt is None or ug_valid_bt is None):
        valid_tgt = target_ids.permute(0, 2, 1).reshape(bt, l) != GAP
        perm_bt, ug_valid_bt = compute_ungapped_perm(valid_tgt)
    stacked = torch.stack([obs_sa, exp_sa, valid_f], dim=-1).permute(0, 2, 1, 3).reshape(bt, l, 3)
    f_sums = hollow_ungapped_flank_sum(stacked, perm_bt, ug_valid_bt, flank_radius=flank_radius).view(b, t, l, 3).permute(0, 2, 1, 3)
    f_obs, f_exp, f_cnt = f_sums[..., 0], f_sums[..., 1], f_sums[..., 2]
    f_ratio = torch.where(f_cnt >= 4.0, f_obs / f_exp.clamp(min=1e-4), w_ratio)

    # 3. Dead-zoned ramps (saturate identically to 1.0 at r_win>=0.92, r_flk>=0.90)
    g_win = ((w_ratio - 0.50) / 0.42).clamp(0.0, 1.0)
    g_flk = ((f_ratio - 0.40) / 0.50).clamp(0.0, 1.0)
    # Zero out when outgroup observation is dropped on the whole row (msa_drop / evo_ctx_drop)
    row_has_obs = (obs_b.any(dim=1, keepdim=True)).to(torch.float32)  # (B, 1, T)
    return torch.stack([g_win * row_has_obs, g_flk * row_has_obs], dim=-1)  # (B, L, T, 2)


@torch.no_grad()
def compute_trimmed_lineage_fidelity(
    target_ids: torch.Tensor,          # (B, L, T)
    p4_fels: torch.Tensor,             # (B_src or B, L, T, 4) float32 outgroup Felsenstein posterior
    m_obs: torch.Tensor,               # (B_src or B, L, T, 1) float32 outgroup observation mask
    *,
    target_mask_pos: torch.Tensor | None = None,
    perm_bt: torch.Tensor | None = None,
    ug_valid_bt: torch.Tensor | None = None,
    flank_radius: int = 16,
    drop_frac: float = 0.10,
    min_drop: int = 2,
    target_gap_free: bool = False,
) -> torch.Tensor:
    """Compute 3-scalar order-statistic trimmed lineage fidelity ``g_trim: (B, L, T, 3)`` in nats.

    Returns ``[win_surp, flk_surp, win_excess]`` where:
      - ``win_surp``: top-``drop_frac`` (min ``min_drop``) trimmed mean of ``-log p4_fels(target_i)`` across window.
      - ``flk_surp``: hollow ungapped ``±flank_radius`` top-``drop_frac`` trimmed mean of ``-log p4_fels(target_i)``.
      - ``win_excess``: ``win_surp - win_ent``, divergence above expected outgroup Felsenstein entropy.

    Fractional top-tail trimming absorbs any single-base synthetic mutation (``< 0.01`` drift on
    ``BASE_PERM`` Jacobians) and removes 15%-mask train vs 1-mask test bias, while preserving
    multi-site (10–40 bp) human lineage turnover / misalignment signal cleanly (3x–19x separation).
    """
    b, l, t = target_ids.shape
    bt = b * t
    device = target_ids.device
    if p4_fels.shape[0] == 1 and b > 1:
        p4_fels = p4_fels.expand(b, -1, -1, -1)
    if m_obs.shape[0] == 1 and b > 1:
        m_obs = m_obs.expand(b, -1, -1, -1)

    m_pos = (target_ids == MASK_ID) if target_mask_pos is None else (target_mask_pos.bool() | (target_ids == MASK_ID))
    obs_b = m_obs.squeeze(-1) > 0.5
    valid_b = ((target_ids >= 1) & (target_ids <= 4)) & (~m_pos) & obs_b  # (B, L, T)

    p4_f = p4_fels.float().clamp(min=1e-4, max=1.0)
    idx_acgt = (target_ids - 1).clamp(0, 3)
    p_hum = p4_f.gather(-1, idx_acgt.unsqueeze(-1)).squeeze(-1).clamp(min=1e-4, max=1.0)
    surp = -torch.log(p_hum)                                               # (B, L, T) in [0, 9.21]
    ent = -(p4_f * torch.log(p4_f)).sum(dim=-1)                            # (B, L, T) in [0, 1.39]

    # Flatten to (BT, L)
    surp_btl = surp.permute(0, 2, 1).contiguous().view(bt, l)
    ent_btl = ent.permute(0, 2, 1).contiguous().view(bt, l)
    valid_btl = valid_b.permute(0, 2, 1).contiguous().view(bt, l)
    row_has_obs = obs_b.any(dim=1).permute(0, 1).contiguous().view(bt, 1).to(torch.float32)  # (BT, 1)

    # 1. Window-level top-tail trimmed mean: O(BT * L log L)
    n_win = valid_btl.sum(dim=1)  # (BT,)
    s_win_masked = torch.where(valid_btl, surp_btl, torch.full_like(surp_btl, -1e9))
    s_win_desc, _ = torch.sort(s_win_masked, dim=1, descending=True)
    k_win = torch.maximum(
        torch.full_like(n_win, int(min_drop)),
        torch.ceil(float(drop_frac) * n_win.to(torch.float32)).long(),
    )
    w_idx = torch.arange(l, device=device).unsqueeze(0)  # (1, L)
    keep_win = (w_idx >= k_win.unsqueeze(1)) & (w_idx < n_win.unsqueeze(1))
    cnt_win = keep_win.sum(dim=1, keepdim=True).to(torch.float32)
    has_win = (n_win.unsqueeze(1) >= 4).to(torch.float32) * row_has_obs
    win_surp = (torch.where(keep_win, s_win_desc, torch.zeros_like(s_win_desc)).sum(dim=1, keepdim=True) / cnt_win.clamp(min=1.0)) * has_win
    win_ent = (torch.where(valid_btl, ent_btl, torch.zeros_like(ent_btl)).sum(dim=1, keepdim=True) / n_win.unsqueeze(1).to(torch.float32).clamp(min=1.0)) * has_win
    win_excess = (win_surp - win_ent) * has_win  # (BT, 1)

    # 2. Hollow ungapped ±flank_radius top-tail trimmed mean: vectorized via unfold
    r = int(flank_radius)
    w_sz = 2 * r + 1
    if not target_gap_free:
        if perm_bt is None or ug_valid_bt is None:
            valid_tgt = target_ids.permute(0, 2, 1).reshape(bt, l) != GAP
            perm_bt, ug_valid_bt = compute_ungapped_perm(valid_tgt)
        surp_u = surp_btl.gather(1, perm_bt)
        valid_u = valid_btl.gather(1, perm_bt) & ug_valid_bt
    else:
        surp_u = surp_btl
        valid_u = valid_btl

    s_pad = F.pad(surp_u, (r, r), value=0.0)
    v_pad = F.pad(valid_u, (r, r), value=False)
    s_unf = s_pad.unfold(1, w_sz, 1)  # (BT, L, 2r+1)
    v_unf = v_pad.unfold(1, w_sz, 1).clone()
    v_unf[:, :, r] = False  # strictly hollow (exclude self j)

    n_flk = v_unf.sum(dim=-1)  # (BT, L)
    s_flk_masked = torch.where(v_unf, s_unf, torch.full_like(s_unf, -1e9))
    s_flk_desc, _ = torch.sort(s_flk_masked, dim=-1, descending=True)
    k_flk = torch.maximum(
        torch.full_like(n_flk, int(min_drop)),
        torch.ceil(float(drop_frac) * n_flk.to(torch.float32)).long(),
    )
    f_idx = torch.arange(w_sz, device=device).view(1, 1, w_sz)
    keep_flk = (f_idx >= k_flk.unsqueeze(-1)) & (f_idx < n_flk.unsqueeze(-1))
    cnt_flk = keep_flk.sum(dim=-1).to(torch.float32)
    flk_raw = torch.where(keep_flk, s_flk_desc, torch.zeros_like(s_flk_desc)).sum(dim=-1) / cnt_flk.clamp(min=1.0)
    flk_u = torch.where(n_flk >= 4, flk_raw, win_surp.expand(bt, l)) * row_has_obs

    if not target_gap_free:
        assert perm_bt is not None and ug_valid_bt is not None
        flk_btl = torch.zeros_like(flk_u).scatter(1, perm_bt, flk_u * ug_valid_bt.to(flk_u.dtype))
    else:
        flk_btl = flk_u

    win_s_btl = win_surp.expand(bt, l)
    win_x_btl = win_excess.expand(bt, l)
    out = torch.stack([win_s_btl, flk_btl, win_x_btl], dim=-1)  # (BT, L, 3)
    return out.view(b, t, l, 3).permute(0, 2, 1, 3).contiguous()  # (B, L, T, 3)


class PointwiseBilinearFusion(nn.Module):
    """Strictly column-local SwiGLU bilinear fusion over ``[h_seq(j), h_evo(j), h_seq(j)*h_evo(j), g_hom(j)]``.

    Learns the exact Bayesian conditional-dependence correction ``Delta_dep(y; S, E)``
    (eliminating additive double-counting of overlapping stop/splice/neutral constraints)
    with ZERO post-fusion horizontal attention (zero off-diagonal mismatch propagation).
    """

    def __init__(self, d_seq: int, d_evo: int, hidden: int | None = None) -> None:
        super().__init__()
        self.d_seq = int(d_seq)
        self.d_evo = int(d_evo)
        self.seq_to_fuse = nn.Identity() if self.d_seq == self.d_evo else nn.Linear(self.d_seq, self.d_evo)
        in_dim = 3 * self.d_evo + 2
        if hidden is None:
            hidden = max(512, int(round((self.d_evo * 4.0 / 3.0) / 64.0) * 64))
        self.hidden = int(hidden)
        self.w_gate_up = nn.Linear(in_dim, 2 * self.hidden)
        self.w_down = nn.Linear(self.hidden, self.d_evo)
        nn.init.normal_(self.w_down.weight, std=0.02)
        nn.init.zeros_(self.w_down.bias)
        self.out_norm = nn.LayerNorm(self.d_evo)
        self.head = nn.Linear(self.d_evo, VOCAB)

    def forward(
        self,
        hs_n: torch.Tensor,   # (..., d_seq)
        he_n: torch.Tensor,   # (..., d_evo)
        g_hom: torch.Tensor,  # (..., 2)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hs_p = self.seq_to_fuse(hs_n)
        u = torch.cat([hs_p, he_n, hs_p * he_n, g_hom.to(he_n.dtype)], dim=-1)
        gate, up = self.w_gate_up(u).chunk(2, dim=-1)
        h_fused = self.out_norm(he_n + self.w_down(F.silu(gate) * up))
        return self.head(h_fused), h_fused


class DualTowerPhyloAxial(nn.Module):
    """PhyloAxial v8.3 Causally Factorized Bayesian Dual-Tower (~35.3M params, Evo-Main + Seq-Helper).

    Defaults (84% Evo-Main + 16% Seq-Helper, all head_dim=64 FlashAttention-2 aligned):
      - Outgroup Clade Encoder: ``d_src=256, src_conv_blocks=2 (±9 bp), clade_row_layers=3`` (~3.35M, full-rank 1:1 with cross_heads=4)
      - Tower 2 (Main Outgroup Evo): ``evo_layers=7, d_evo=512, evo_heads=8, evo_cross_heads=4, evo_ffn=1216`` (~26.2M)
      - Tower 1 (Helper Seq Syntax): ``seq_layers=6, dim=256, heads=4, ffn=768`` (~5.76M)
      - ``fusion_mode="phylobayes_v83"`` (v8.3 default):
          1) Neural Empirical-Bayes rate prior ``pi_k(h_evo)`` over K=8 exact Felsenstein tree likelihoods;
          2) Zero-leak outgroup-quality FIRE bias ``[clade_win_cov, clade_outgroup_agree]`` + per-head gap bias;
          3) 20-dim indel & shallow/deep depth-split outgroup profile ``evo_ctx_20``;
          4) De-neutralized syntax residual ``z_syntax`` (``z_seq = z_neutral.detach() + z_syntax``) fused via
             ``H^(1/3)`` entropy gate + 5-scalar ``g_trim`` (``+q90/q50`` entropy-weighted flank orthology).
      - Backward-compatible with legacy ``v8.2`` (``"entropy_film"``), ``v8.1`` (``"bilinear"``), and ``v8`` (``"additive"``).
    """

    def __init__(
        self,
        *,
        # Tower 1 (Target DNA + Rate-Map Syntax Helper)
        dim: int = 256,
        heads: int = 4,
        seq_layers: int = 6,
        ffn: int = 768,
        tgt_conv_blocks: int = 1,
        # Tower 2 (Main Pure Outgroup Co-Evolution)
        d_src: int = 256,
        src_conv_blocks: int = 2,
        clade_row_layers: int = 3,
        pool_heads: int = 4,
        d_evo: int = 512,
        evo_heads: int = 8,
        evo_cross_heads: int | None = None,
        evo_layers: int = 7,
        evo_ffn: int = 1216,
        # Shared config
        stats_dim: int = 0,
        stats_dropout: float = 0.0,
        multiscale_rope: bool = True,
        fels_n_rates: int = len(DEFAULT_FELS_RATES),
        fels_logit_residual: bool = True,
        fire_mode: str = "log",
        neutral_head: bool = True,
        neutral_window_comp: bool = True,
        row_gate: bool = True,
        value_residual: bool = True,
        diff_cross: bool = True,
        fusion_mode: str = "phylobayes_v83",
    ) -> None:
        super().__init__()
        self.arch = "dual_phylo_axial"
        assert fusion_mode in ("phylobayes_v83", "entropy_film", "bilinear", "additive"), f"Unknown fusion_mode={fusion_mode!r}"
        self.fusion_mode = str(fusion_mode)
        self.is_v83 = (self.fusion_mode == "phylobayes_v83")
        self.dim = int(dim)
        self.heads = int(heads)
        self.seq_layers = int(seq_layers)
        self.ffn = int(ffn)
        self.tgt_conv_blocks = int(tgt_conv_blocks)

        self.d_src = int(d_src)
        self.src_conv_blocks = int(src_conv_blocks)
        self.clade_row_layers = int(clade_row_layers)
        self.pool_heads = int(pool_heads)
        self.d_evo = int(d_evo)
        self.evo_heads = int(evo_heads)
        if evo_cross_heads is not None:
            self.evo_cross_heads = int(evo_cross_heads)
        else:
            self.evo_cross_heads = max(1, int(evo_heads) // 2) if self.is_v83 else int(evo_heads)
        self.evo_layers = int(evo_layers)
        self.evo_ffn = int(evo_ffn)
        assert self.seq_layers >= 1 and self.evo_layers >= 1, "Both seq_layers and evo_layers must be >= 1"

        self.stats_dim = int(stats_dim)
        self.stats_dropout = float(stats_dropout)
        self.multiscale_rope = bool(multiscale_rope)
        self.fels_n_rates = int(fels_n_rates)
        self.fels_logit_residual = bool(fels_logit_residual)
        self.fire_mode = str(fire_mode)
        self.use_neutral_head = bool(neutral_head)
        self.neutral_window_comp = bool(neutral_window_comp)
        self.row_gate = bool(row_gate)
        self.value_residual = bool(value_residual)
        self.diff_cross = bool(diff_cross)
        # Compatibility attributes for eval/training scripts
        self.evo_ctx_version = 3
        self.use_clade_evo_ctx = True

        # ── Tower 1: Pure Target DNA + Base-Agnostic Rate-Map Syntax Tower ──
        self.target_embed = nn.Embedding(VOCAB, self.dim)
        self.target_local_convs = nn.ModuleList(
            [
                DepthwiseGatedConvBlock(self.dim, kernel_size=7, dilation=d, zero_init_out=True)
                for d in [1, 2, 4][: max(0, self.tgt_conv_blocks)]
            ]
        )
        rate_in = self.fels_n_rates + 1  # [rate_post(K), log_l_tree(1)] — strictly base-agnostic
        self.rate_ctx_proj = nn.Sequential(
            nn.Linear(rate_in, 64),
            nn.SiLU(),
            nn.Linear(64, self.dim),
        )
        nn.init.normal_(self.rate_ctx_proj[-1].weight, std=1e-3)
        nn.init.zeros_(self.rate_ctx_proj[-1].bias)

        if self.stats_dim > 0:
            self.stats_proj_seq = nn.Linear(self.stats_dim, self.dim)
            nn.init.normal_(self.stats_proj_seq.weight, std=1e-3)
            nn.init.zeros_(self.stats_proj_seq.bias)
            self.stats_proj_evo = nn.Linear(self.stats_dim, self.d_evo)
            nn.init.normal_(self.stats_proj_evo.weight, std=1e-3)
            nn.init.zeros_(self.stats_proj_evo.bias)
        else:
            self.stats_proj_seq = None
            self.stats_proj_evo = None

        self.seq_blocks = nn.ModuleList(
            [
                TargetRowBlock(
                    self.dim, self.heads, self.ffn,
                    layer_idx=idx, multiscale_rope=multiscale_rope,
                    row_gate=self.row_gate, value_residual=self.value_residual,
                )
                for idx in range(self.seq_layers)
            ]
        )
        self.seq_norm = nn.LayerNorm(self.dim)
        self.head_seq = nn.Linear(self.dim, VOCAB)
        self.head_seq_aux = nn.Linear(self.dim, VOCAB)

        # ── Tower 2: Pure Outgroup Co-Evolution Tower (ZERO target_ids) ──
        self.source_encoder = SourceLocalEncoder(d_src=self.d_src, n_blocks=self.src_conv_blocks)
        self.clade_pool = VectorizedCladePool(d_src=self.d_src, pool_heads=self.pool_heads, fire_mode=self.fire_mode)
        self.clade_row_blocks = nn.ModuleList(
            [CladeRowBlock(self.d_src, multiscale_rope=multiscale_rope) for _ in range(max(0, self.clade_row_layers))]
        )
        n_kv_banks = 2 if self.evo_layers >= 2 else 1
        self.clade_kv_banks = nn.ModuleList(
            [CladeKVBank(self.d_src, self.evo_cross_heads, self.d_evo // self.evo_heads) for _ in range(n_kv_banks)]
        )
        evo_in = (self.fels_n_rates + 12) if self.is_v83 else (self.fels_n_rates + 5)
        self.evo_in_proj = nn.Sequential(
            nn.Linear(evo_in, 128),
            nn.SiLU(),
            nn.Linear(128, self.d_evo),
        )
        self.evo_blocks = nn.ModuleList(
            [
                EvoAxialBlock(
                    self.d_evo, self.evo_heads, self.evo_ffn,
                    layer_idx=idx, cross_heads=self.evo_cross_heads,
                    multiscale_rope=multiscale_rope, row_gate=self.row_gate,
                    value_residual=self.value_residual, diff_cross=self.diff_cross,
                    fire_mode=self.fire_mode,
                    cross_in_extra=2 if self.is_v83 else 0,
                    cross_gap_bias=self.is_v83,
                )
                for idx in range(self.evo_layers)
            ]
        )
        self.evo_norm = nn.LayerNorm(self.d_evo)
        self.head_evo_aux = nn.Linear(self.d_evo, VOCAB)
        if self.fusion_mode == "bilinear":
            self.fusion_head = PointwiseBilinearFusion(self.dim, self.d_evo)
            self.head_evo = None
            self.seq_alpha_proj = None
            self.evo_film = None
        elif self.fusion_mode in ("phylobayes_v83", "entropy_film"):
            self.fusion_head = None
            self.head_evo = nn.Linear(self.d_evo, VOCAB)
            g_dim = 5 if self.is_v83 else 3
            self.evo_film = nn.Linear(g_dim, 2 * self.d_evo)
            nn.init.zeros_(self.evo_film.weight)
            nn.init.zeros_(self.evo_film.bias)
            self.seq_alpha_proj = nn.Linear(self.d_evo, 1)
            nn.init.zeros_(self.seq_alpha_proj.weight)
            nn.init.zeros_(self.seq_alpha_proj.bias)
        else:
            self.fusion_head = None
            self.evo_film = None
            self.head_evo = nn.Linear(self.d_evo, VOCAB)
            # Legacy v8 pure-outgroup fusion gate alpha_seq(h_evo) in (0, 2), init 1.0
            self.seq_alpha_proj = nn.Linear(self.d_evo, 1)
            nn.init.zeros_(self.seq_alpha_proj.weight)
            nn.init.zeros_(self.seq_alpha_proj.bias)

        if self.fels_logit_residual:
            self.fels_beta_proj = nn.Linear(self.d_evo, 1)
            nn.init.zeros_(self.fels_beta_proj.weight)
            nn.init.constant_(self.fels_beta_proj.bias, -0.2)
            self.fels_beta_aux_proj = nn.Linear(self.d_evo, 1)
            nn.init.zeros_(self.fels_beta_aux_proj.weight)
            nn.init.constant_(self.fels_beta_aux_proj.bias, -0.2)
            if self.is_v83:
                # Neural Empirical-Bayes contextual rate prior pi_k(h_evo) over K Felsenstein rates
                # Zero-init -> uniform 1/K prior -> exact v8.2 equivalence at step 0!
                self.rate_prior_proj = nn.Linear(self.d_evo, self.fels_n_rates)
                nn.init.zeros_(self.rate_prior_proj.weight)
                nn.init.zeros_(self.rate_prior_proj.bias)
                self.rate_prior_aux_proj = nn.Linear(self.d_evo, self.fels_n_rates)
                nn.init.zeros_(self.rate_prior_aux_proj.weight)
                nn.init.zeros_(self.rate_prior_aux_proj.bias)
            else:
                self.rate_prior_proj = None
                self.rate_prior_aux_proj = None
        else:
            self.fels_beta_proj = None
            self.fels_beta_aux_proj = None
            self.rate_prior_proj = None
            self.rate_prior_aux_proj = None

        if self.use_neutral_head:
            self.neutral_head = NeutralLocalHead(
                stats_dim=self.stats_dim,
                emb_dim=24,
                hidden=256,
                stats_dropout=min(0.10, self.stats_dropout),
                use_window_comp=self.neutral_window_comp,
            )
        else:
            self.neutral_head = None

    def _encode_clades_and_kv(
        self,
        source_ids: torch.Tensor,
        clade_id: torch.Tensor,
        clade_onehot: torch.Tensor,
        in_clade_dist: torch.Tensor,
        in_clade_min_dist: torch.Tensor | None,
        dist_scale: float,
        *,
        is_identity_clade: bool = False,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor]:
        src_h = self.source_encoder(source_ids)
        src_clade, clade_present, clade_has_base = self.clade_pool(
            src_h, source_ids, clade_id, clade_onehot, in_clade_dist,
            in_clade_min_dist=in_clade_min_dist, dist_scale=dist_scale,
            is_identity_clade=is_identity_clade,
        )
        if len(self.clade_row_blocks) > 0:
            b, l, c, d_s = src_clade.shape
            valid_c = clade_has_base.permute(0, 2, 1).contiguous().reshape(b * c, l)
            pos_c = torch.cumsum(valid_c.long(), dim=1)
            cos_c, sin_c = self.clade_row_blocks[0].rope.precompute(pos_c)
            key_mask_c = build_row_key_mask(valid_c, legacy_eye_mask=False)
            c_dtype = (
                torch.get_autocast_dtype("cuda")
                if (src_clade.is_cuda and torch.is_autocast_enabled())
                else src_clade.dtype
            )
            cos_c = cos_c.to(c_dtype)
            sin_c = sin_c.to(c_dtype)
            xc = src_clade.permute(0, 2, 1, 3).contiguous().reshape(b * c, l, d_s)
            for cblk in self.clade_row_blocks:
                xc = cblk(xc, cos_c, sin_c, key_mask_c)
            src_clade = xc.view(b, c, l, d_s).permute(0, 2, 1, 3).contiguous()
        kv_stages = [bank(src_clade) for bank in self.clade_kv_banks]
        return kv_stages, clade_present, clade_has_base

    def _run_evo_tower(
        self,
        source_ids: torch.Tensor,          # (B, L, N)
        target_species: torch.Tensor,      # (B, T)
        clade_id: torch.Tensor,
        clade_onehot: torch.Tensor,
        in_clade_dist: torch.Tensor,
        clade_dist: torch.Tensor,
        evo_ctx: torch.Tensor,             # (B, T, L, K+5 or K+12)
        *,
        in_clade_min_dist: torch.Tensor | None = None,
        target_stats: torch.Tensor | None = None,
        msa_drop_mask: torch.Tensor | None = None,
        dist_scale: float = DEFAULT_DIST_SCALE,
        is_identity_clade: bool = False,
        c_base_prob: torch.Tensor | None = None,
        c_has_obs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pure outgroup co-evolution tower (ZERO ``target_ids`` input!). Returns ``h_evo (B, L, T, d_evo)``."""
        b, t, l, _ = evo_ctx.shape
        bt = b * t
        c = clade_onehot.shape[1]
        device = evo_ctx.device

        kv_stages, clade_present, clade_has_base = self._encode_clades_and_kv(
            source_ids, clade_id, clade_onehot, in_clade_dist, in_clade_min_dist, dist_scale,
            is_identity_clade=is_identity_clade,
        )

        # Pure outgroup initial query: Felsenstein tree features + optional species stats (NO target_embed!)
        ye = self.evo_in_proj(evo_ctx.to(self.evo_in_proj[0].weight.dtype))  # (B, T, L, d_evo)
        if self.stats_proj_evo is not None and target_stats is not None:
            st = target_stats.to(device=device, dtype=ye.dtype)
            if self.training and self.stats_dropout > 0.0:
                keep = (torch.rand((b, t, 1), device=device) >= self.stats_dropout).to(st.dtype)
                st = st * keep
            ye = ye + self.stats_proj_evo(st).unsqueeze(2)

        tc_dist = clade_dist[target_species]  # (B, T, C)
        target_clades = clade_id[target_species]  # (B, T)
        own_clade = F.one_hot(target_clades, num_classes=c).bool()  # (B, T, C)
        allowed = (~own_clade)[:, None, :, :] & clade_present[:, None, None, :]  # (B, 1, T, C)
        if msa_drop_mask is not None:
            keep_msa = (~msa_drop_mask.to(device=device, dtype=torch.bool)).view(b, 1, 1, 1)
            allowed = allowed & keep_msa

        has_any_bool = allowed.any(dim=-1, keepdim=True)  # (B, 1, T, 1)
        safe_allowed = allowed.clone()
        safe_allowed[..., 0] = safe_allowed[..., 0] | (~has_any_bool.squeeze(-1))

        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if (ye.is_cuda and torch.is_autocast_enabled())
            else ye.dtype
        )
        pos_e = torch.arange(1, l + 1, device=device, dtype=torch.long).unsqueeze(0).expand(bt, l)
        cos_e, sin_e = self.evo_blocks[0].row_attn.rope.precompute(pos_e)
        cos_e = cos_e.to(compute_dtype)
        sin_e = sin_e.to(compute_dtype)
        cross_mask_bias = (
            torch.zeros(safe_allowed.shape, dtype=compute_dtype, device=device)
            .masked_fill_(~safe_allowed, float("-inf"))
            .unsqueeze(2)
        )  # (B, 1, 1, T, C)
        has_any_key = has_any_bool.to(compute_dtype)

        tc_extra: torch.Tensor | None = None
        clade_is_gap: torch.Tensor | None = None
        if self.is_v83:
            if c_base_prob is None or c_has_obs is None:
                c_base_prob, c_has_obs = compute_clade_base_summary(
                    source_ids, clade_onehot, is_identity_clade=is_identity_clade,
                )
            tc_extra = compute_outgroup_clade_quality(c_base_prob, c_has_obs, allowed.squeeze(1))
            clade_is_gap = (~clade_has_base).to(compute_dtype)

        precomp_d = (tc_dist.float() / float(dist_scale)).clamp(min=0.0)
        precomp_log3 = (
            torch.stack([torch.log1p(0.5 * precomp_d), torch.log1p(2.0 * precomp_d), torch.log1p(10.0 * precomp_d)], dim=-1)
            if self.fire_mode == "log" else None
        )

        mid_layer = max(1, self.evo_layers // 2)
        v0_e = None
        for idx, blk in enumerate(self.evo_blocks):
            k_st, v_st = kv_stages[0 if (len(kv_stages) == 1 or idx < mid_layer) else 1]
            ye, v0_e = blk(
                ye, k_st, v_st, tc_dist,
                cos=cos_e, sin=sin_e,
                cross_mask_bias=cross_mask_bias, has_any_key=has_any_key,
                v0=v0_e, dist_scale=dist_scale,
                precomp_d=precomp_d, precomp_log3=precomp_log3,
                tc_extra=tc_extra, clade_is_gap=clade_is_gap,
            )
        return ye.permute(0, 2, 1, 3).contiguous()  # (B, L, T, d_evo)

    def _run_seq_tower(
        self,
        target_ids: torch.Tensor,          # (B, L, T)
        rate_ctx_9: torch.Tensor,          # (B, T, L, K+1) base-agnostic rate map
        *,
        target_stats: torch.Tensor | None = None,
        target_gap_free: bool = False,
        perm_bt: torch.Tensor | None = None,
        ug_valid_bt: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pure target DNA + base-agnostic rate-map syntax tower (ZERO outgroup A/C/G/T bases!)."""
        b, l, t = target_ids.shape
        bt = b * t
        device = target_ids.device

        tok_btl = target_ids.permute(0, 2, 1).contiguous()  # (B, T, L)
        if target_gap_free:
            pos_t = torch.arange(1, l + 1, device=device, dtype=torch.long).unsqueeze(0).expand(bt, l)
            cos, sin = self.seq_blocks[0].row_attn.rope.precompute(pos_t)
            row_key_mask = None
            x = self.target_embed(tok_btl)
            if len(self.target_local_convs) > 0:
                xf = x.reshape(bt, l, self.dim)
                for blk in self.target_local_convs:
                    xf = blk(xf, valid_mask=None)
                x = xf.view(b, t, l, self.dim)
        else:
            flat_t = tok_btl.reshape(bt, l)
            valid_t = flat_t != GAP
            if perm_bt is None or ug_valid_bt is None:
                perm_bt, ug_valid_bt = compute_ungapped_perm(valid_t)
            pos_t = torch.cumsum(valid_t.long(), dim=1)
            cos, sin = self.seq_blocks[0].row_attn.rope.precompute(pos_t)
            row_key_mask = build_row_key_mask(valid_t, legacy_eye_mask=False)
            x = self.target_embed(tok_btl)
            if len(self.target_local_convs) > 0:
                x = apply_ungapped_conv_blocks(
                    x.reshape(bt, l, self.dim), valid_t, self.target_local_convs,
                    perm=perm_bt, ug_valid=ug_valid_bt,
                ).view(b, t, l, self.dim)

        x = x + self.rate_ctx_proj(rate_ctx_9.to(x.dtype))
        if self.stats_proj_seq is not None and target_stats is not None:
            st = target_stats.to(device=device, dtype=x.dtype)
            if self.training and self.stats_dropout > 0.0:
                keep = (torch.rand((b, t, 1), device=device) >= self.stats_dropout).to(st.dtype)
                st = st * keep
            x = x + self.stats_proj_seq(st).unsqueeze(2)

        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x.is_cuda and torch.is_autocast_enabled())
            else x.dtype
        )
        cos = cos.to(compute_dtype)
        sin = sin.to(compute_dtype)

        v0_s = None
        for blk in self.seq_blocks:
            x, v0_s = blk(x, cos=cos, sin=sin, row_key_mask=row_key_mask, v0=v0_s)
        return x.permute(0, 2, 1, 3).contiguous()  # (B, L, T, dim)

    def _compute_evo_logits(
        self,
        h_evo_norm: torch.Tensor,
        z_fels: torch.Tensor | None,
        m_obs: torch.Tensor | None,
        *,
        aux: bool = False,
        msa_keep_mask: torch.Tensor | None = None,
        logL_rel: torch.Tensor | None = None,
        z_fels_keep_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        head = self.head_evo_aux if (aux or self.head_evo is None) else self.head_evo
        logits = head(h_evo_norm)
        beta_proj = self.fels_beta_aux_proj if (aux or self.head_evo is None) else self.fels_beta_proj
        rate_proj = self.rate_prior_aux_proj if (aux or self.head_evo is None) else self.rate_prior_proj
        if beta_proj is not None and m_obs is not None:
            m_eff = m_obs.float()
            if z_fels_keep_mask is not None:
                m_eff = m_eff * z_fels_keep_mask.to(m_eff.dtype)
            beta = F.softplus(beta_proj(h_evo_norm).float())
            if rate_proj is not None and logL_rel is not None:
                # Exact Neural Empirical-Bayes rate marginalization over K Felsenstein CTMC rates
                log_pi = F.log_softmax(rate_proj(h_evo_norm).float(), dim=-1).unsqueeze(-1)
                logL_mix = torch.logsumexp(log_pi + logL_rel.float(), dim=-2)
                log_p4 = F.log_softmax(logL_mix, dim=-1).clamp(min=-25.0, max=0.0)
                z_res = log_p4 - log_p4.mean(dim=-1, keepdim=True)
            elif z_fels is not None:
                z_res = z_fels.float()
            else:
                z_res = None
            if z_res is not None:
                delta = (beta * m_eff * z_res).to(logits.dtype)
                logits = logits.clone()
                logits[..., 1:5] = logits[..., 1:5] + delta
        if msa_keep_mask is not None:
            logits = logits * msa_keep_mask.to(logits.dtype)
        return logits

    @torch.no_grad()
    def encode_source_context(
        self,
        source_ids: torch.Tensor,          # (B_src=1, L, N)
        clade_id: torch.Tensor,
        clade_onehot: torch.Tensor,
        in_clade_dist: torch.Tensor,
        clade_dist: torch.Tensor,
        *,
        in_clade_min_dist: torch.Tensor | None = None,
        phylo_pack: dict[str, object] | None = None,
        query_species: int | None = None,
        target_stats: torch.Tensor | None = None,
        dist_scale: float = DEFAULT_DIST_SCALE,
        is_identity_clade: bool = False,
    ) -> dict[str, object]:
        """Precompute static Tower 2 output (``h_evo``, ``z_fels``, ``m_obs``) & ``rate_ctx_9`` ONCE.

        Because Tower 2 has ZERO dependence on ``target_ids``, caching its hidden states
        makes ``forward_with_source_cache()`` run ONLY the lightweight cross-attn-free Tower 1
        (4-6x faster dense Jacobian / saturation mutagenesis).
        """
        assert phylo_pack is not None
        device = source_ids.device
        if query_species is not None:
            q_sp = int(query_species)
            mask_sp = (clade_id == clade_id[q_sp])
            cached_fels = felsenstein_single_leaf(source_ids, phylo_pack, q_sp, mask_species=mask_sp)
            t_sp = torch.full((source_ids.shape[0], 1), q_sp, dtype=torch.long, device=device)
            c_base_prob: torch.Tensor | None = None
            c_has_obs: torch.Tensor | None = None
            allow_tc: torch.Tensor | None = None
            if self.is_v83:
                c_base_prob, c_has_obs = compute_clade_base_summary(
                    source_ids, clade_onehot, is_identity_clade=is_identity_clade,
                )
                clade_pres = c_has_obs.sum(dim=1) > 0.5
                own_c = F.one_hot(clade_id[t_sp], num_classes=clade_onehot.shape[1]).bool()
                allow_tc = (~own_c) & clade_pres[:, None, :]
            feat_out = build_outgroup_felsenstein_features(
                source_ids if self.is_v83 else None,
                t_sp, phylo_pack,
                clade_id=clade_id, clade_onehot=clade_onehot, clade_dist=clade_dist,
                dist_scale=dist_scale, is_identity_clade=is_identity_clade,
                cached_fels=cached_fels,
                rich_evo_ctx=self.is_v83, return_logL_rel=self.is_v83,
            )
            if self.is_v83:
                evo_ctx, rate_ctx_9, z_fels, m_obs, fels_lrt, p4_fels, logL_rel = feat_out
            else:
                evo_ctx, rate_ctx_9, z_fels, m_obs, fels_lrt, p4_fels = feat_out
                logL_rel = None
            h_evo = self._run_evo_tower(
                source_ids, t_sp, clade_id, clade_onehot, in_clade_dist, clade_dist, evo_ctx,
                in_clade_min_dist=in_clade_min_dist, target_stats=target_stats,
                dist_scale=dist_scale, is_identity_clade=is_identity_clade,
                c_base_prob=c_base_prob, c_has_obs=c_has_obs,
            )
            return {
                "h_evo": h_evo,
                "rate_ctx_9": rate_ctx_9,
                "z_fels": z_fels,
                "logL_rel": logL_rel,
                "m_obs": m_obs,
                "fels_lrt": fels_lrt,
                "p4_fels": p4_fels,
                "c_base_prob": c_base_prob,
                "c_has_obs": c_has_obs,
                "allow_tc": allow_tc,
                "has_target_stats": target_stats is not None,
                "source_ids": source_ids,
                "clade_id": clade_id,
                "clade_onehot": clade_onehot,
                "in_clade_dist": in_clade_dist,
                "in_clade_min_dist": in_clade_min_dist,
                "clade_dist": clade_dist,
                "phylo_pack": phylo_pack,
                "dist_scale": dist_scale,
                "query_species": q_sp,
                "is_identity_clade": is_identity_clade,
                "cached_fels": cached_fels,
            }
        # Generic non-single-query fallback: cache Felsenstein downward messages
        down_logL, down_len, down_obs = felsenstein_inside_outside(source_ids, phylo_pack)
        return {
            "h_evo": None,
            "cached_fels": ("full", down_logL, down_len, down_obs),
            "source_ids": source_ids,
            "clade_id": clade_id,
            "clade_onehot": clade_onehot,
            "in_clade_dist": in_clade_dist,
            "in_clade_min_dist": in_clade_min_dist,
            "clade_dist": clade_dist,
            "phylo_pack": phylo_pack,
            "dist_scale": dist_scale,
            "query_species": None,
            "is_identity_clade": is_identity_clade,
        }

    def forward_hidden(
        self,
        target_ids: torch.Tensor,          # (B, L, T)
        source_ids: torch.Tensor | None,   # (B, L, N)
        target_species: torch.Tensor,      # (B, T)
        clade_id: torch.Tensor,
        clade_onehot: torch.Tensor,
        in_clade_dist: torch.Tensor,
        clade_dist: torch.Tensor,
        *,
        in_clade_min_dist: torch.Tensor | None = None,
        phylo_pack: dict[str, object] | None = None,
        target_mask_pos: torch.Tensor | None = None,
        target_stats: torch.Tensor | None = None,
        msa_drop_mask: torch.Tensor | None = None,
        tower2_drop_mask: torch.Tensor | None = None,
        evo_ctx_drop_mask: torch.Tensor | None = None,
        dist_scale: float = DEFAULT_DIST_SCALE,
        source_cache: dict[str, object] | None = None,
        precomputed_fels: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        is_identity_clade: bool = False,
        target_gap_free: bool = False,
    ) -> tuple:
        """Run decoupled Tower 1 (``h_seq``), Tower 2 (``h_evo``), and trimmed ``g_hom``.

        Compiled as a single graph by ``torch.compile`` during training.
        """
        b, l, t = target_ids.shape
        device = target_ids.device

        # Compute ungapped target permutation once if target contains GAPs
        perm_bt: torch.Tensor | None = None
        ug_valid_bt: torch.Tensor | None = None
        if not target_gap_free:
            valid_t = target_ids.permute(0, 2, 1).reshape(b * t, l) != GAP
            perm_bt, ug_valid_bt = compute_ungapped_perm(valid_t)

        # Fast path: single-query cached Tower 2 (Jacobian / mutagenesis)
        if source_cache is not None and source_cache.get("h_evo") is not None:
            can_use_hevo = (self.stats_proj_evo is None) or (target_stats is None) or bool(source_cache.get("has_target_stats", False))
            if can_use_hevo:
                h_evo = source_cache["h_evo"]            # type: ignore[assignment]
                rate_ctx_9 = source_cache["rate_ctx_9"]  # type: ignore[assignment]
                z_fels = source_cache["z_fels"]          # type: ignore[assignment]
                logL_rel = source_cache.get("logL_rel")  # type: ignore[assignment]
                m_obs = source_cache["m_obs"]            # type: ignore[assignment]
                fels_lrt = source_cache["fels_lrt"]      # type: ignore[assignment]
                p4_fels = source_cache["p4_fels"]        # type: ignore[assignment]
                if h_evo.shape[0] == 1 and b > 1:
                    h_evo = h_evo.expand(b, -1, -1, -1)
                    rate_ctx_9 = rate_ctx_9.expand(b, -1, -1, -1)
                    z_fels = z_fels.expand(b, -1, -1, -1)
                    m_obs = m_obs.expand(b, -1, -1, -1)
                    fels_lrt = fels_lrt.expand(b, -1, -1)
                    p4_fels = p4_fels.expand(b, -1, -1, -1)
                    if logL_rel is not None:
                        logL_rel = logL_rel.expand(b, -1, -1, -1, -1)
                if msa_drop_mask is not None:
                    keep_m = (~msa_drop_mask.to(device=device, dtype=torch.bool))
                    k_rates = self.fels_n_rates
                    keep_r = keep_m[:, None, None, None]
                    r_post = torch.where(keep_r, rate_ctx_9[..., :k_rates], torch.full_like(rate_ctx_9[..., :k_rates], 1.0 / float(k_rates)))
                    r_len = torch.where(keep_r, rate_ctx_9[..., k_rates:], torch.zeros_like(rate_ctx_9[..., k_rates:]))
                    rate_ctx_9 = torch.cat([r_post, r_len], dim=-1)
                    m_obs = m_obs * keep_r.to(m_obs.dtype)
                    if logL_rel is not None:
                        logL_rel = torch.where(keep_r.unsqueeze(-1), logL_rel, torch.zeros_like(logL_rel))
                h_seq = self._run_seq_tower(
                    target_ids, rate_ctx_9, target_stats=target_stats,
                    target_gap_free=target_gap_free, perm_bt=perm_bt, ug_valid_bt=ug_valid_bt,
                )
                if self.is_v83:
                    g3 = compute_trimmed_lineage_fidelity(
                        target_ids, p4_fels, m_obs, target_mask_pos=target_mask_pos,
                        perm_bt=perm_bt, ug_valid_bt=ug_valid_bt, target_gap_free=target_gap_free,
                    )
                    c_bp = source_cache["c_base_prob"]  # type: ignore[assignment]
                    c_ho = source_cache["c_has_obs"]    # type: ignore[assignment]
                    a_tc = source_cache["allow_tc"]     # type: ignore[assignment]
                    if msa_drop_mask is not None:
                        a_tc = a_tc.expand(b, -1, -1) & (~msa_drop_mask.to(device=device, dtype=torch.bool)).view(b, 1, 1)
                    g2 = compute_flank_orthology_quantiles(
                        target_ids, c_bp, c_ho, a_tc, p4_fels, m_obs, target_mask_pos=target_mask_pos,
                    )
                    g_hom = torch.cat([g3, g2], dim=-1)
                    return h_seq, h_evo, z_fels, m_obs, fels_lrt, g_hom, logL_rel
                if self.fusion_mode == "entropy_film":
                    g_hom = compute_trimmed_lineage_fidelity(
                        target_ids, p4_fels, m_obs, target_mask_pos=target_mask_pos,
                        perm_bt=perm_bt, ug_valid_bt=ug_valid_bt, target_gap_free=target_gap_free,
                    )
                else:
                    g_hom = compute_deadzoned_orthology_fidelity(
                        target_ids, p4_fels, m_obs, target_mask_pos=target_mask_pos,
                        perm_bt=perm_bt, ug_valid_bt=ug_valid_bt, target_gap_free=target_gap_free,
                    )
                return h_seq, h_evo, z_fels, m_obs, fels_lrt, g_hom

        assert phylo_pack is not None
        cached_fels = precomputed_fels
        src_in = source_ids
        if source_cache is not None:
            if src_in is None:
                src_in = source_cache["source_ids"]  # type: ignore[assignment]
            cf_raw = source_cache.get("cached_fels")
            if cf_raw is not None and cached_fels is None:
                if isinstance(cf_raw, tuple) and len(cf_raw) == 4 and cf_raw[0] == "full":
                    _, d_ll, d_len, d_obs = cf_raw
                    if d_ll.shape[0] == 1 and b > 1:
                        d_ll = d_ll.expand(b, -1, -1, -1, -1)
                        d_len = d_len.expand(b, -1, -1)
                        d_obs = d_obs.expand(b, -1, -1)
                    cached_fels = gather_target_felsenstein(d_ll, d_len, d_obs, target_species, phylo_pack)
                else:
                    cached_fels = cf_raw  # type: ignore[assignment]

        assert src_in is not None
        if src_in.shape[0] == 1 and b > 1:
            src_in = src_in.expand(b, -1, -1)

        c_bp_s: torch.Tensor | None = None
        c_ho_s: torch.Tensor | None = None
        if self.is_v83:
            c_bp_s, c_ho_s = compute_clade_base_summary(
                src_in, clade_onehot, is_identity_clade=is_identity_clade,
            )

        feat_out = build_outgroup_felsenstein_features(
            src_in, target_species, phylo_pack,
            clade_id=clade_id, clade_onehot=clade_onehot, clade_dist=clade_dist,
            dist_scale=dist_scale, is_identity_clade=is_identity_clade,
            msa_drop_mask=msa_drop_mask, evo_ctx_drop_mask=evo_ctx_drop_mask,
            cached_fels=cached_fels, b_target=b,
            rich_evo_ctx=self.is_v83, return_logL_rel=self.is_v83,
        )
        if self.is_v83:
            evo_ctx, rate_ctx_9, z_fels, m_obs, fels_lrt, p4_fels, logL_rel = feat_out
        else:
            evo_ctx, rate_ctx_9, z_fels, m_obs, fels_lrt, p4_fels = feat_out
            logL_rel = None

        # Tower 1: pure target DNA + base-agnostic rate map
        h_seq = self._run_seq_tower(
            target_ids, rate_ctx_9, target_stats=target_stats,
            target_gap_free=target_gap_free, perm_bt=perm_bt, ug_valid_bt=ug_valid_bt,
        )
        # Tower 2: pure outgroup co-evolution (ZERO target_ids)
        h_evo = self._run_evo_tower(
            src_in, target_species, clade_id, clade_onehot, in_clade_dist, clade_dist, evo_ctx,
            in_clade_min_dist=in_clade_min_dist, target_stats=target_stats,
            msa_drop_mask=msa_drop_mask, dist_scale=dist_scale, is_identity_clade=is_identity_clade,
            c_base_prob=c_bp_s, c_has_obs=c_ho_s,
        )
        if self.is_v83:
            assert c_bp_s is not None and c_ho_s is not None
            g3 = compute_trimmed_lineage_fidelity(
                target_ids, p4_fels, m_obs, target_mask_pos=target_mask_pos,
                perm_bt=perm_bt, ug_valid_bt=ug_valid_bt, target_gap_free=target_gap_free,
            )
            clade_pres = c_ho_s.sum(dim=1) > 0.5
            own_c = F.one_hot(clade_id[target_species], num_classes=clade_onehot.shape[1]).bool()
            allow_tc = (~own_c) & clade_pres[:, None, :]
            if msa_drop_mask is not None:
                allow_tc = allow_tc & (~msa_drop_mask.to(device=device, dtype=torch.bool)).view(b, 1, 1)
            g2 = compute_flank_orthology_quantiles(
                target_ids, c_bp_s, c_ho_s, allow_tc, p4_fels, m_obs, target_mask_pos=target_mask_pos,
            )
            g_hom = torch.cat([g3, g2], dim=-1)
            return h_seq, h_evo, z_fels, m_obs, fels_lrt, g_hom, logL_rel
        if self.fusion_mode == "entropy_film":
            g_hom = compute_trimmed_lineage_fidelity(
                target_ids, p4_fels, m_obs, target_mask_pos=target_mask_pos,
                perm_bt=perm_bt, ug_valid_bt=ug_valid_bt, target_gap_free=target_gap_free,
            )
        else:
            g_hom = compute_deadzoned_orthology_fidelity(
                target_ids, p4_fels, m_obs, target_mask_pos=target_mask_pos,
                perm_bt=perm_bt, ug_valid_bt=ug_valid_bt, target_gap_free=target_gap_free,
            )
        return h_seq, h_evo, z_fels, m_obs, fels_lrt, g_hom

    def forward_with_source_cache(
        self,
        target_ids: torch.Tensor,
        target_species: torch.Tensor,
        source_cache: dict[str, object],
        *,
        target_mask_pos: torch.Tensor | None = None,
        target_stats: torch.Tensor | None = None,
        msa_drop_mask: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
        query_target: int = 0,
        return_neutral: bool = False,
        target_gap_free: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        cached_q = source_cache.get("query_species")
        if cached_q is not None and (not torch.compiler.is_compiling()) and (target_species != int(cached_q)).any():  # type: ignore[arg-type]
            raise ValueError(
                f"source_cache was precomputed for query_species={cached_q}, "
                f"got mismatched target_species={target_species.unique().tolist()}"
            )
        return self.forward(
            target_ids,
            None,
            target_species,
            source_cache["clade_id"],          # type: ignore[arg-type]
            source_cache["clade_onehot"],      # type: ignore[arg-type]
            source_cache["in_clade_dist"],     # type: ignore[arg-type]
            source_cache["clade_dist"],        # type: ignore[arg-type]
            in_clade_min_dist=source_cache.get("in_clade_min_dist"),  # type: ignore[arg-type]
            phylo_pack=source_cache["phylo_pack"],  # type: ignore[arg-type]
            target_mask_pos=target_mask_pos,
            target_stats=target_stats,
            msa_drop_mask=msa_drop_mask,
            dist_scale=float(source_cache["dist_scale"]),  # type: ignore[arg-type]
            query_pos=query_pos,
            query_target=query_target,
            return_neutral=return_neutral,
            source_cache=source_cache,
            is_identity_clade=bool(source_cache.get("is_identity_clade", False)),
            target_gap_free=target_gap_free,
        )

    def forward_neutral(
        self,
        seq_ids: torch.Tensor,
        target_stats: torch.Tensor | None = None,
        *,
        mask_sel: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
        query_target: int = 0,
        target_gap_free: bool = False,
    ) -> torch.Tensor:
        if self.neutral_head is None:
            raise RuntimeError("This checkpoint was built without neutral_head=True")
        logits = self.neutral_head(seq_ids, target_stats=target_stats, target_gap_free=target_gap_free)
        if mask_sel is not None:
            return logits[mask_sel]
        if query_pos is not None:
            batch_idx = torch.arange(logits.shape[0], device=logits.device)
            return logits[batch_idx, query_pos, query_target]
        return logits

    def forward(
        self,
        target_ids: torch.Tensor,
        source_ids: torch.Tensor | None,
        target_species: torch.Tensor,
        clade_id: torch.Tensor,
        clade_onehot: torch.Tensor,
        in_clade_dist: torch.Tensor,
        clade_dist: torch.Tensor,
        *,
        in_clade_min_dist: torch.Tensor | None = None,
        phylo_pack: dict[str, object] | None = None,
        target_mask_pos: torch.Tensor | None = None,
        target_stats: torch.Tensor | None = None,
        msa_drop_mask: torch.Tensor | None = None,
        tower2_drop_mask: torch.Tensor | None = None,
        seq_fuse_drop_mask: torch.Tensor | None = None,
        evo_ctx_drop_mask: torch.Tensor | None = None,
        z_fels_drop_mask: torch.Tensor | None = None,
        dist_scale: float = DEFAULT_DIST_SCALE,
        mask_sel: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
        query_target: int = 0,
        return_neutral: bool = False,
        return_fels_lrt: bool = False,
        return_aux: bool = False,
        return_tower_logits: bool = False,
        neutral_seq_ids: torch.Tensor | None = None,
        neutral_mask_sel: torch.Tensor | None = None,
        source_cache: dict[str, object] | None = None,
        precomputed_fels: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        is_identity_clade: bool = False,
        target_gap_free: bool = False,
    ) -> torch.Tensor | tuple:
        fh_out = self.forward_hidden(
            target_ids, source_ids, target_species,
            clade_id, clade_onehot, in_clade_dist, clade_dist,
            in_clade_min_dist=in_clade_min_dist, phylo_pack=phylo_pack,
            target_mask_pos=target_mask_pos, target_stats=target_stats,
            msa_drop_mask=msa_drop_mask, evo_ctx_drop_mask=evo_ctx_drop_mask,
            dist_scale=dist_scale, source_cache=source_cache,
            precomputed_fels=precomputed_fels,
            is_identity_clade=is_identity_clade, target_gap_free=target_gap_free,
        )
        if self.is_v83:
            h_seq, h_evo, z_fels, m_obs, fels_lrt, g_hom, logL_rel = fh_out
        else:
            h_seq, h_evo, z_fels, m_obs, fels_lrt, g_hom = fh_out
            logL_rel = None

        # Build msa_keep (Tower 2 aux & rate_ctx), evo_active (Tower 2 main fusion), seq_fuse_keep, and z_fels_keep masks.
        # Windows with zero outgroup observations across all L positions (e.g., primate-only loci at inference)
        # automatically route to standalone N=1 head_seq, matching msa_drop_mask=True during training.
        b, l, t, _ = h_seq.shape
        row_has_obs = (m_obs > 0.5).any(dim=1, keepdim=True).expand(b, l, t, 1)
        if evo_ctx_drop_mask is not None:
            row_has_obs = row_has_obs | evo_ctx_drop_mask.to(device=h_seq.device, dtype=torch.bool).view(b, 1, 1, 1)
        msa_keep_full: torch.Tensor | None = None
        if msa_drop_mask is not None:
            msa_keep_full = (~msa_drop_mask.to(device=h_seq.device, dtype=torch.bool)).view(b, 1, 1, 1).expand(b, l, t, 1)
        evo_active_full: torch.Tensor = row_has_obs if msa_keep_full is None else (msa_keep_full & row_has_obs)
        if tower2_drop_mask is not None:
            t2_keep = (~tower2_drop_mask.to(device=h_seq.device, dtype=torch.bool)).view(b, 1, 1, 1).expand(b, l, t, 1)
            evo_active_full = evo_active_full & t2_keep
        seq_fuse_keep_full: torch.Tensor | None = None
        if seq_fuse_drop_mask is not None:
            seq_fuse_keep_full = (~seq_fuse_drop_mask.to(device=h_seq.device, dtype=torch.bool)).view(b, 1, 1, 1).expand(b, l, t, 1)
        zf_keep_full: torch.Tensor | None = None
        if z_fels_drop_mask is not None:
            zf_keep_full = (~z_fels_drop_mask.to(device=h_seq.device, dtype=torch.bool)).view(b, 1, 1, 1).expand(b, l, t, 1)

        # Compute NeutralLocalHead ONCE if needed for either return_neutral or v8.3 de-neutralized syntax residual
        n_logits_full: torch.Tensor | None = None
        if self.neutral_head is not None and (return_neutral or self.is_v83):
            if neutral_seq_ids is not None:
                n_seq_in = neutral_seq_ids
            else:
                # Strictly hollow 7-mer never reads center MASK_ID; map any off-center MASK_ID to GAP defensively
                n_seq_in = torch.where(target_ids == MASK_ID, torch.zeros_like(target_ids), target_ids)
            n_logits_full = self.neutral_head(n_seq_in, target_stats=target_stats, target_gap_free=target_gap_free)

        if mask_sel is not None:
            hs_n = self.seq_norm(h_seq[mask_sel])
            he_n = self.evo_norm(h_evo[mask_sel])
            zf_s = z_fels[mask_sel]
            ll_s = logL_rel[mask_sel] if logL_rel is not None else None
            mo_s = m_obs[mask_sel]
            gh_s = g_hom[mask_sel]
            mk_s = msa_keep_full[mask_sel] if msa_keep_full is not None else None
            ea_s = evo_active_full[mask_sel] if evo_active_full is not None else None
            sf_s = seq_fuse_keep_full[mask_sel] if seq_fuse_keep_full is not None else None
            zk_s = zf_keep_full[mask_sel] if zf_keep_full is not None else None
            zn_s = n_logits_full[mask_sel] if n_logits_full is not None else None
        elif query_pos is not None:
            batch_idx = torch.arange(b, device=h_seq.device)
            hs_n = self.seq_norm(h_seq[batch_idx, query_pos, query_target])
            he_n = self.evo_norm(h_evo[batch_idx, query_pos, query_target])
            zf_s = z_fels[batch_idx, query_pos, query_target]
            ll_s = logL_rel[batch_idx, query_pos, query_target] if logL_rel is not None else None
            mo_s = m_obs[batch_idx, query_pos, query_target]
            gh_s = g_hom[batch_idx, query_pos, query_target]
            mk_s = msa_keep_full[batch_idx, query_pos, query_target] if msa_keep_full is not None else None
            ea_s = evo_active_full[batch_idx, query_pos, query_target] if evo_active_full is not None else None
            sf_s = seq_fuse_keep_full[batch_idx, query_pos, query_target] if seq_fuse_keep_full is not None else None
            zk_s = zf_keep_full[batch_idx, query_pos, query_target] if zf_keep_full is not None else None
            zn_s = n_logits_full[batch_idx, query_pos, query_target] if n_logits_full is not None else None
        else:
            hs_n = self.seq_norm(h_seq)
            he_n = self.evo_norm(h_evo)
            zf_s = z_fels
            ll_s = logL_rel
            mo_s = m_obs
            gh_s = g_hom
            mk_s = msa_keep_full
            ea_s = evo_active_full
            sf_s = seq_fuse_keep_full
            zk_s = zf_keep_full
            zn_s = n_logits_full

        logits_seq_raw = self.head_seq(hs_n)
        # In v8.3: head_seq outputs pure de-neutralized syntax z_syntax; standalone N=1 / seq_aux adds
        # centered detached z_neutral so fusion has ZERO gate(x)*CpG double-counting!
        z_neu_c: torch.Tensor | None = None
        if self.is_v83 and zn_s is not None:
            z_n4 = zn_s[..., 1:5].detach().float()
            z_neu_c = (z_n4 - z_n4.mean(dim=-1, keepdim=True)).to(logits_seq_raw.dtype)
            logits_seq_total = logits_seq_raw.clone()
            logits_seq_total[..., 1:5] = logits_seq_total[..., 1:5] + z_neu_c
        else:
            logits_seq_total = logits_seq_raw

        if self.fusion_mode in ("phylobayes_v83", "entropy_film"):
            assert self.evo_film is not None and self.seq_alpha_proj is not None
            film_g, film_d = self.evo_film(gh_s.to(he_n.dtype)).chunk(2, dim=-1)
            he_mod = (1.0 + film_g) * he_n + film_d
            logits_evo_main = self._compute_evo_logits(
                he_mod, zf_s, mo_s, aux=False, msa_keep_mask=ea_s,
                logL_rel=ll_s, z_fels_keep_mask=zk_s,
            )
            with torch.no_grad():
                lp_e = F.log_softmax(logits_evo_main[..., 1:5].float(), dim=-1)
                h_norm = (-(torch.exp(lp_e) * lp_e).sum(dim=-1, keepdim=True) / math.log(4.0)).clamp(0.0, 1.0)
                u_evo = h_norm.clamp(min=1e-6).pow(1.0 / 3.0) if self.is_v83 else torch.sqrt(h_norm.clamp(min=1e-6))
            gate = (torch.sigmoid(self.seq_alpha_proj(he_mod).float()) * u_evo).to(logits_seq_raw.dtype)
            if sf_s is not None:
                gate = torch.where(sf_s, gate, torch.zeros_like(gate)) + 0.0 * gate
            # v8.3 fuses pure de-neutralized z_syntax (logits_seq_raw); N=1 fallback uses calibrated logits_seq_total!
            logits_fused = logits_evo_main + gate * logits_seq_raw
            if ea_s is not None:
                main_logits = torch.where(ea_s, logits_fused, logits_seq_total) + 0.0 * logits_fused + 0.0 * logits_seq_total
            else:
                main_logits = logits_fused + (0.0 * logits_seq_total if self.training else 0.0)
            if return_tower_logits:
                logits_evo = self._compute_evo_logits(
                    he_n, zf_s, mo_s, aux=True, msa_keep_mask=ea_s,
                    logL_rel=ll_s, z_fels_keep_mask=zk_s,
                )
                return main_logits, logits_seq_total, logits_evo
        elif self.fusion_head is not None:
            # v8.1: Pointwise bilinear SwiGLU fusion (learns exact Bayes Delta_dep with zero post-fusion RowAttn)
            logits_fused, h_fused = self.fusion_head(hs_n, he_n, gh_s)
            if self.fels_beta_proj is not None and zf_s is not None and mo_s is not None:
                beta = F.softplus(self.fels_beta_proj(h_fused).float())
                delta = (beta * mo_s.float() * zf_s.float()).to(logits_fused.dtype)
                logits_fused = logits_fused.clone()
                logits_fused[..., 1:5] = logits_fused[..., 1:5] + delta
            if ea_s is not None:
                # Route N=1 / tower2_drop directly to standalone head_seq; keep 0.0* both for DDP safety
                main_logits = torch.where(ea_s, logits_fused, logits_seq_total) + 0.0 * logits_fused + 0.0 * logits_seq_total
            else:
                main_logits = logits_fused + (0.0 * logits_seq_total if self.training else 0.0)
            if return_tower_logits:
                logits_evo = self._compute_evo_logits(he_n, zf_s, mo_s, aux=True, msa_keep_mask=ea_s)
                return main_logits, logits_seq_total, logits_evo
        else:
            assert self.seq_alpha_proj is not None
            alpha_raw = (2.0 * torch.sigmoid(self.seq_alpha_proj(he_n).float())).to(logits_seq_total.dtype)
            if ea_s is not None:
                alpha_seq = torch.where(ea_s, alpha_raw, torch.ones_like(alpha_raw)) + 0.0 * alpha_raw
            else:
                alpha_seq = alpha_raw
            logits_evo = self._compute_evo_logits(he_n, zf_s, mo_s, aux=False, msa_keep_mask=ea_s)
            main_logits = alpha_seq * logits_seq_total + logits_evo
            if return_tower_logits:
                return main_logits, logits_seq_total, logits_evo

        # Slice neutral logits for return_neutral (reusing already-computed n_logits_full!)
        n_logits: torch.Tensor | None = None
        if return_neutral and n_logits_full is not None:
            if neutral_mask_sel is not None:
                n_logits = n_logits_full[neutral_mask_sel]
            elif query_pos is not None:
                batch_idx = torch.arange(b, device=h_seq.device)
                n_logits = n_logits_full[batch_idx, query_pos, query_target]
            else:
                n_logits = n_logits_full

        if return_aux:
            seq_aux = self.head_seq_aux(hs_n)
            if z_neu_c is not None:
                seq_aux = seq_aux.clone()
                seq_aux[..., 1:5] = seq_aux[..., 1:5] + z_neu_c
            evo_aux = self._compute_evo_logits(
                he_n, zf_s, mo_s, aux=True, msa_keep_mask=mk_s,
                logL_rel=ll_s, z_fels_keep_mask=zk_s,
            )
            return main_logits, n_logits, fels_lrt, seq_aux, evo_aux

        if not return_neutral:
            return (main_logits, fels_lrt) if return_fels_lrt else main_logits
        return (main_logits, n_logits, fels_lrt) if return_fels_lrt else (main_logits, n_logits)


def load_dual_phylo_axial(ckpt_path: Path, cfg: dict, device: torch.device) -> tuple[DualTowerPhyloAxial, dict]:
    """Load a trained ``DualTowerPhyloAxial`` checkpoint and its config dict."""
    fels_rates_cfg = cfg.get("fels_rates")
    fels_n_rates = len(fels_rates_cfg) if fels_rates_cfg is not None else len(DEFAULT_FELS_RATES)
    model = DualTowerPhyloAxial(
        dim=int(cfg.get("dim", 384)),
        heads=int(cfg.get("heads", 6)),
        seq_layers=int(cfg.get("seq_layers", 8)),
        ffn=int(cfg.get("ffn", 1024)),
        tgt_conv_blocks=int(cfg.get("tgt_conv_blocks", 1)),
        d_src=int(cfg.get("d_src", 256)),
        src_conv_blocks=int(cfg.get("src_conv_blocks", 1)),
        clade_row_layers=int(cfg.get("clade_row_layers", 2)),
        pool_heads=int(cfg.get("pool_heads", 4)),
        d_evo=int(cfg.get("d_evo", 384)),
        evo_heads=int(cfg.get("evo_heads", 6)),
        evo_cross_heads=cfg.get("evo_cross_heads"),
        evo_layers=int(cfg.get("evo_layers", 6)),
        evo_ffn=int(cfg.get("evo_ffn", 1024)),
        stats_dim=int(cfg.get("stats_dim", 0)),
        stats_dropout=0.0,
        multiscale_rope=bool(cfg.get("multiscale_rope", True)),
        fels_n_rates=fels_n_rates,
        fels_logit_residual=bool(cfg.get("fels_logit_residual", True)),
        fire_mode=str(cfg.get("fire_mode", "log")),
        neutral_head=bool(cfg.get("neutral_head", True)),
        neutral_window_comp=bool(cfg.get("neutral_window_comp", True)),
        row_gate=bool(cfg.get("row_gate", True)),
        value_residual=bool(cfg.get("value_residual", True)),
        diff_cross=bool(cfg.get("diff_cross", True)),
        fusion_mode=str(cfg.get("fusion_mode", "additive")),
    )
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval().to(device)
    return model, cfg

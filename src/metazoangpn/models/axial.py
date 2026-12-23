"""Symmetric Phylogeny-Aware Axial MSA Transformer.

Species-agnostic: no species-id embedding, no clade discretisation, no
reference column.  Row attention uses per-species ungapped RoPE coordinates;
column attention uses a continuous phylogenetic bias from the pairwise
distance matrix D plus a learned self-pair bias.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

GAP, MASK_ID, VOCAB = 0, 5, 6

# Global physical distance scale (substitutions per site) so pairwise distances
# keep identical evolutionary meaning across clades of wildly different depths
# (e.g. Primates max ~0.15 vs Vertebrata max ~2.5).
DEFAULT_DIST_SCALE: float = 1.0


def resolve_dist_scale(model_path: Path | None, explicit: float | None) -> float | None:
    """Resolve distance scale: explicit CLI flag > sibling config.json > None."""
    if explicit is not None:
        return float(explicit)
    if model_path is not None:
        cfg_path = Path(model_path).parent / "config.json"
        if cfg_path.is_file():
            try:
                val = json.loads(cfg_path.read_text()).get("dist_scale")
                if val is not None:
                    return float(val)
            except Exception:
                pass
    return None


def resolve_stats_dim(model_path: Path | None) -> int:
    """Read ``stats_dim`` from sibling ``config.json`` (default 0 for legacy checkpoints)."""
    if model_path is not None:
        cfg_path = Path(model_path).parent / "config.json"
        if cfg_path.is_file():
            try:
                return int(json.loads(cfg_path.read_text()).get("stats_dim") or 0)
            except Exception:
                pass
    return 0


def resolve_col_attention_flags(
    model_path: Path | None,
    mask_key_shield: bool | None = None,
    deadzone_tau: float | None = None,
) -> tuple[bool, float]:
    """Resolve ``(mask_key_shield, deadzone_tau)``: CLI > sibling ``config.json`` > defaults."""
    shield = False
    tau = 0.0
    if model_path is not None:
        cfg_path = Path(model_path).parent / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text())
                shield = bool(cfg.get("mask_key_shield", False))
                tau = float(cfg.get("deadzone_tau") or 0.0)
            except Exception:
                pass
    if mask_key_shield is not None:
        shield = bool(mask_key_shield)
    if deadzone_tau is not None:
        tau = float(deadzone_tau)
    return shield, tau


def build_deadzone_mask(
    dist: torch.Tensor,
    tau: float,
    present: torch.Tensor | None = None,
    q_max: float = 0.35,
    auto_ratio: float = 0.10,
    auto_min: float = 0.015,
    auto_max: float = 0.20,
) -> torch.Tensor:
    """Adaptive phylogenetic deadzone mask over present relatives.

    - ``tau == 0``: disabled (all True).
    - ``tau < 0`` (auto mode, e.g. ``-1``, calibrated for 4d neutral tree scale):
      ``tau_{b,i} = min(q_{q_max}(d_{b,i}), clamp(auto_ratio * median_present(d_i), auto_min, auto_max))``
      (0 when ``n_other == 0``).
    - ``tau > 0`` (legacy fixed cap):
      ``tau_{b,i} = min(tau, quantile_{q_max}(d_i))``.

    Absent/padded species and self are pushed to ``+inf`` so they never distort
    the per-window quantile.  Uses static-shape ``torch.sort`` + ``gather``.
    """
    if dist.dim() == 2:
        dist = dist.unsqueeze(0)
    b, n, _ = dist.shape
    if present is not None and b == 1 and present.shape[0] > 1:
        dist = dist.expand(present.shape[0], -1, -1)
        b = present.shape[0]
    if n <= 1 or tau == 0.0:
        return torch.ones((b, n, n), dtype=torch.bool, device=dist.device)
    eye = torch.eye(n, dtype=torch.bool, device=dist.device).unsqueeze(0)
    invalid = eye if present is None else (eye | (~present[:, None, :].bool()))
    off = dist.masked_fill(invalid, float("inf"))
    sorted_off = torch.sort(off, dim=-1).values  # (B, N, N)
    n_other = (~invalid).sum(dim=-1)  # (B, N)
    q_idx = ((n_other - 1).clamp(min=0).float() * float(q_max)).round().long()
    q_val = sorted_off.gather(-1, q_idx.unsqueeze(-1)).squeeze(-1)
    if tau < 0.0:
        med_idx = ((n_other - 1).clamp(min=0).float() * 0.5).ceil().long()
        med_d = sorted_off.gather(-1, med_idx.unsqueeze(-1)).squeeze(-1)
        tau_cap = (med_d * float(auto_ratio)).clamp(min=float(auto_min), max=float(auto_max))
    else:
        tau_cap = torch.full_like(q_val, float(tau))
    tau_i = torch.where(n_other > 0, torch.minimum(q_val, tau_cap), torch.zeros_like(q_val))
    return dist >= tau_i.unsqueeze(-1)


# ---------------------------------------------------------------- model
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class RoPE(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def precompute(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # pos: (B*N, L) -> cos, sin: (B*N, 1, L, d) in float32
        angles = pos.float()[..., None] * self.inv_freq  # (B*N, L, d/2)
        cos = torch.cos(angles).repeat_interleave(2, dim=-1)[:, None]
        sin = torch.sin(angles).repeat_interleave(2, dim=-1)[:, None]
        return cos, sin

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        pos: torch.Tensor | None = None,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ):
        # q,k: (B, heads, L, d)
        if cos is None or sin is None:
            assert pos is not None, "pos or (cos, sin) must be provided"
            cos, sin = self.precompute(pos)
        cos_q = cos.to(q.dtype)
        sin_q = sin.to(q.dtype)
        out_q = q * cos_q + rotate_half(q) * sin_q
        out_k = k * cos_q + rotate_half(k) * sin_q
        return out_q, out_k


def build_row_key_mask(
    valid: torch.Tensor,
    legacy_eye_mask: bool = False,
) -> torch.Tensor:
    """Build row-attention key mask.

    Default (``legacy_eye_mask=False``) keeps shape ``(B*N, 1, 1, L)`` so SDPA
    never materialises an ``L x L`` attention mask matrix.  All-gap rows open
    all keys so ``softmax`` never produces ``NaN`` (their outputs are ignored
    via ``present=False`` in ``ColumnAttention`` and loss masking).
    """
    if legacy_eye_mask:
        l = valid.shape[1]
        eye = torch.eye(l, dtype=torch.bool, device=valid.device)[None, None]
        return valid[:, None, None, :] | eye
    has_token = valid.any(dim=1, keepdim=True)  # (B*N, 1)
    safe_valid = valid | (~has_token)
    return safe_valid[:, None, None, :]  # strictly (B*N, 1, 1, L)


def build_dist_features(dist: torch.Tensor, dist_scale: float | None = None) -> torch.Tensor:
    """Precompute continuous phylogenetic distance features ``(B, N, N, 3)``."""
    denom = dist_scale if dist_scale is not None else dist.max().clamp(min=1e-6)
    d_norm = dist / denom
    return torch.stack([d_norm, d_norm ** 2, torch.log1p(d_norm * 10.0)], dim=-1)


class RowAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.rope = RoPE(dim // heads)

    def forward(
        self,
        x: torch.Tensor,
        tokens: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        legacy_eye_mask: bool = False,
    ):
        # x: (B*N, L, H); tokens: (B*N, L)
        b, l, d = x.shape
        qkv = self.qkv(x).view(b, l, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # (B, h, L, dh)
        if cos is None or sin is None or key_mask is None:
            valid = tokens != GAP
            if cos is None or sin is None:
                pos = torch.cumsum(valid.long(), dim=1) * valid.long()
                cos, sin = self.rope.precompute(pos)
            if key_mask is None:
                key_mask = build_row_key_mask(valid, legacy_eye_mask=legacy_eye_mask)
        q, k = self.rope(q, k, cos=cos, sin=sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        out = out.transpose(1, 2).reshape(b, l, d)
        return self.out(out)


class ColumnAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.bias_mlp = nn.Sequential(
            nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, heads)
        )
        self.self_bias = nn.Parameter(torch.zeros(heads))

    def forward(
        self,
        x: torch.Tensor,
        dist: torch.Tensor,
        present: torch.Tensor,
        dist_scale: float | None = None,
        dist_feats: torch.Tensor | None = None,
        eye: torch.Tensor | None = None,
        col_key: torch.Tensor | None = None,
        col_mask_bias: torch.Tensor | None = None,
        bnl_layout: bool = False,
    ):
        # x: (B, N, L, D) when bnl_layout=True, else (B, L, N, D)
        if bnl_layout:
            b, n, l, d = x.shape
            qkv = self.qkv(x).view(b, n, l, 3, self.heads, d // self.heads)
            q, k, v = qkv.permute(3, 0, 2, 4, 1, 5).unbind(0)  # (B, L, h, N, dh)
        else:
            b, l, n, d = x.shape
            qkv = self.qkv(x).view(b, l, n, 3, self.heads, d // self.heads)
            q, k, v = qkv.permute(3, 0, 1, 4, 2, 5).unbind(0)  # (B, L, h, N, dh)

        if dist_feats is None:
            dist_feats = build_dist_features(dist, dist_scale)
        if eye is None:
            eye = torch.eye(n, device=x.device, dtype=torch.bool)[None, None]

        bias = self.bias_mlp(dist_feats).permute(0, 3, 1, 2)  # (B, h, N, N)
        bias = bias + self.self_bias[None, :, None, None] * eye
        if col_mask_bias is not None:
            # Precomputed single-head additive bias (B, 1_or_L, 1, N, N); fused by Triton.
            mask_b = col_mask_bias if col_mask_bias.dtype == q.dtype else col_mask_bias.to(q.dtype)
            attn_mask = bias.to(q.dtype)[:, None] + mask_b
        else:
            if col_key is None:
                # absent species are masked; biological indel gaps are kept as keys
                col_key = present[:, None, None, :].bool() | eye  # (B, 1, N, N)
            if col_key.shape[1] == 1:
                attn_mask = bias.to(q.dtype).masked_fill(~col_key, float("-inf"))[:, None]
            else:
                attn_mask = bias.to(q.dtype)[:, None].masked_fill(~col_key[:, :, None, :, :], float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        if bnl_layout:
            out = out.permute(0, 3, 1, 2, 4).reshape(b, n, l, d)
        else:
            out = out.permute(0, 1, 3, 2, 4).reshape(b, l, n, d)
        return self.out(out)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int) -> None:
        super().__init__()
        self.row_norm = nn.LayerNorm(dim)
        self.row_attn = RowAttention(dim, heads)
        self.col_norm = nn.LayerNorm(dim)
        self.col_attn = ColumnAttention(dim, heads)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        tokens_bnl: torch.Tensor,
        dist: torch.Tensor,
        present: torch.Tensor,
        dist_scale: float | None = None,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        row_key_mask: torch.Tensor | None = None,
        dist_feats: torch.Tensor | None = None,
        col_eye: torch.Tensor | None = None,
        col_key: torch.Tensor | None = None,
        col_mask_bias: torch.Tensor | None = None,
        legacy_eye_mask: bool = False,
    ) -> torch.Tensor:
        b, n, l, d = x.shape
        h = self.row_attn(
            self.row_norm(x).reshape(b * n, l, d),
            tokens_bnl.reshape(b * n, l),
            cos=cos,
            sin=sin,
            key_mask=row_key_mask,
            legacy_eye_mask=legacy_eye_mask,
        ).reshape(b, n, l, d)
        x = x + h
        h = self.col_attn(
            self.col_norm(x),
            dist,
            present,
            dist_scale,
            dist_feats=dist_feats,
            eye=col_eye,
            col_key=col_key,
            col_mask_bias=col_mask_bias,
            bnl_layout=True,
        )
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x


class AxialMSA(nn.Module):
    def __init__(
        self,
        n_species: int,
        length: int,
        dim: int = 512,
        heads: int = 8,
        layers: int = 8,
        ffn: int = 2048,
        stats_dim: int = 0,
        stats_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.token = nn.Embedding(VOCAB, dim)
        self.stats_dim = int(stats_dim)
        self.stats_dropout = float(stats_dropout)
        if self.stats_dim > 0:
            # Pure ID-free genomic composition vector (GC, CpG O/E, 16-dim 2-mer).
            # Small init ensures near-identity perturbation at start of training.
            self.stats_proj = nn.Linear(self.stats_dim, dim)
            nn.init.normal_(self.stats_proj.weight, std=1e-3)
            nn.init.zeros_(self.stats_proj.bias)
        else:
            self.stats_proj = None
        self.blocks = nn.ModuleList(
            [Block(dim, heads, ffn) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, VOCAB)

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        dist: torch.Tensor,
        present: torch.Tensor,
        dist_scale: float | None = None,
        *,
        legacy_eye_mask: bool = False,
        species_stats: torch.Tensor | None = None,
        mask_key_shield: bool = False,
        deadzone_tau: float = 0.0,
    ) -> torch.Tensor:
        """Run the axial backbone with precomputed RoPE/masks/distance features.

        Returns hidden states of shape ``(B, L, N, D)`` (pre-``norm``/``head``).
        Static-shape friendly for ``torch.compile``.
        """
        if dist.dim() == 2:
            dist = dist.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        tokens_bnl = tokens.permute(0, 2, 1).contiguous()  # (B, N, L)
        b, n, l = tokens_bnl.shape

        flat_tokens = tokens_bnl.reshape(b * n, l)
        valid = flat_tokens != GAP
        pos = torch.cumsum(valid.long(), dim=1) * valid.long()
        cos, sin = self.blocks[0].row_attn.rope.precompute(pos)
        row_key_mask = build_row_key_mask(valid, legacy_eye_mask=legacy_eye_mask)

        dist_feats = build_dist_features(dist, dist_scale)
        col_eye = torch.eye(n, device=tokens.device, dtype=torch.bool)[None, None]
        allowed = present[:, None, None, :].bool()  # (B, 1, 1, N)
        if deadzone_tau != 0.0:
            allowed = allowed & build_deadzone_mask(dist, deadzone_tau, present=present)[:, None, :, :]
        if mask_key_shield:
            allowed = allowed & (tokens != MASK_ID)[:, :, None, :]  # (B, L, N, N)
        col_key = allowed | col_eye

        x = self.token(tokens_bnl)  # (B, N, L, H)
        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x.is_cuda and torch.is_autocast_enabled())
            else x.dtype
        )
        # Cast RoPE cos/sin and precompute single-head additive column mask bias ONCE for all blocks.
        cos = cos.to(compute_dtype)
        sin = sin.to(compute_dtype)
        col_mask_bias = (
            torch.zeros(col_key.shape, dtype=compute_dtype, device=x.device)
            .masked_fill_(~col_key, float("-inf"))
            .unsqueeze(2)
        )  # (B, 1_or_L, 1, N, N)
        if self.stats_proj is not None and species_stats is not None:
            st = species_stats.to(device=x.device, dtype=x.dtype)
            if st.dim() == 2:
                st = st.unsqueeze(0).expand(b, -1, -1)
            if self.training and self.stats_dropout > 0.0:
                # Per-row dropout without rescaling so zero vectors degrade gracefully at inference.
                keep = (torch.rand((b, n, 1), device=x.device) >= self.stats_dropout).to(st.dtype)
                st = st * keep
            x = x + self.stats_proj(st).unsqueeze(2)
        for block in self.blocks:
            x = block(
                x,
                tokens_bnl,
                dist,
                present,
                dist_scale,
                cos=cos,
                sin=sin,
                row_key_mask=row_key_mask,
                dist_feats=dist_feats,
                col_eye=col_eye,
                col_key=col_key,
                col_mask_bias=col_mask_bias,
                legacy_eye_mask=legacy_eye_mask,
            )
        return x.permute(0, 2, 1, 3)  # (B, L, N, H)

    def forward(
        self,
        tokens: torch.Tensor,
        dist: torch.Tensor,
        present: torch.Tensor,
        dist_scale: float | None = None,
        *,
        legacy_eye_mask: bool = False,
        species_stats: torch.Tensor | None = None,
        mask_key_shield: bool = False,
        deadzone_tau: float = 0.0,
        return_hidden: bool = False,
        mask_sel: torch.Tensor | None = None,
        query_pos: torch.Tensor | int | None = None,
        query_species: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        - Default: returns full logits ``(B, L, N, V)``.
        - ``return_hidden=True``: returns pre-norm hidden states ``(B, L, N, D)``.
        - ``mask_sel``: boolean tensor ``(B, L, N)``; applies ``norm + head`` only
          on selected positions and returns ``(K, V)`` inside ``DDP.forward``
          while keeping ``forward_hidden`` statically shaped for ``torch.compile``.
        - ``query_pos`` & ``query_species``: slices the target coordinate per
          batch item before ``norm + head`` and returns ``(B, V)`` (for VEP).
        """
        h = self.forward_hidden(
            tokens,
            dist,
            present,
            dist_scale=dist_scale,
            legacy_eye_mask=legacy_eye_mask,
            species_stats=species_stats,
            mask_key_shield=mask_key_shield,
            deadzone_tau=deadzone_tau,
        )
        if return_hidden:
            return h
        if mask_sel is not None:
            return self.head(self.norm(h[mask_sel]))  # (K, V)
        if query_pos is not None and query_species is not None:
            b = h.shape[0]
            if isinstance(query_pos, int) and isinstance(query_species, int):
                h_sel = h[:, query_pos, query_species]
            else:
                rows = torch.arange(b, device=h.device)
                pos_t = query_pos if torch.is_tensor(query_pos) else torch.full((b,), query_pos, device=h.device, dtype=torch.long)
                sp_t = query_species if torch.is_tensor(query_species) else torch.full((b,), query_species, device=h.device, dtype=torch.long)
                h_sel = h[rows, pos_t, sp_t]
            return self.head(self.norm(h_sel))  # (B, V)
        return self.head(self.norm(h))  # (B, L, N, V)

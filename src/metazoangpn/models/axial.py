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


# ---------------------------------------------------------------- model
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class RoPE(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor):
        # q,k: (B, heads, L, d); pos: (B, L)
        angles = pos.float()[..., None] * self.inv_freq  # (B, L, d/2)
        cos = torch.cos(angles).repeat_interleave(2, dim=-1)[:, None]
        sin = torch.sin(angles).repeat_interleave(2, dim=-1)[:, None]
        out_q = q * cos + rotate_half(q) * sin
        out_k = k * cos + rotate_half(k) * sin
        # keep the input dtype so bf16 inference does not silently promote to fp32
        return out_q.to(q.dtype), out_k.to(k.dtype)


class RowAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.rope = RoPE(dim // heads)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor):
        # x: (B*N, L, H); tokens: (B*N, L)
        b, l, d = x.shape
        qkv = self.qkv(x).view(b, l, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # (B, h, L, dh)
        pos = torch.cumsum((tokens != GAP).long(), dim=1) * (tokens != GAP).long()
        q, k = self.rope(q, k, pos)
        valid = tokens != GAP
        # allow self so all-gap rows do not produce NaN (their outputs are unused)
        key_mask = valid[:, None, None, :] | torch.eye(l, dtype=torch.bool, device=x.device)[None, None]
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

    def forward(self, x: torch.Tensor, dist: torch.Tensor, present: torch.Tensor, dist_scale: float | None = None):
        # x: (B, L, N, H); dist: (B, N, N) normalised; present: (B, N)
        b, l, n, d = x.shape
        qkv = self.qkv(x).view(b, l, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(3, 0, 1, 4, 2, 5).unbind(0)  # (B, L, h, N, dh)

        denom = dist_scale if dist_scale is not None else dist.max().clamp(min=1e-6)
        d_norm = dist / denom
        feats = torch.stack(
            [d_norm, d_norm ** 2, torch.log1p(d_norm * 10.0)], dim=-1
        )  # (B, N, N, 3)
        bias = self.bias_mlp(feats).permute(0, 3, 1, 2)  # (B, h, N, N)
        eye = torch.eye(n, device=x.device, dtype=torch.bool)[None, None]
        bias = bias + self.self_bias[None, :, None, None] * eye

        # absent species are masked; biological indel gaps are kept as keys
        # keep shape (B, 1, h, N, N) so SDPA broadcasts over L without materialising L copies
        key = present[:, None, None, :].bool() | eye  # (B, 1, N, N)
        attn_mask = bias.to(q.dtype).masked_fill(~key, float("-inf"))[:, None]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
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

    def forward(self, x, tokens, dist, present, dist_scale=None):
        b, n, l, d = x.shape
        h = self.row_attn(
            self.row_norm(x).reshape(b * n, l, d), tokens.reshape(b * n, l)
        ).reshape(b, n, l, d)
        x = x + h
        h = self.col_attn(
            self.col_norm(x).permute(0, 2, 1, 3), dist, present, dist_scale
        ).permute(0, 2, 1, 3)
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x


class AxialMSA(nn.Module):
    def __init__(self, n_species: int, length: int, dim: int = 512,
                 heads: int = 8, layers: int = 8, ffn: int = 2048) -> None:
        super().__init__()
        self.token = nn.Embedding(VOCAB, dim)
        self.blocks = nn.ModuleList(
            [Block(dim, heads, ffn) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, VOCAB)

    def forward(self, tokens, dist, present, dist_scale=None):
        # tokens (B,L,N)
        if dist.dim() == 2:
            dist = dist.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        x = self.token(tokens.permute(0, 2, 1))  # (B,N,L,H)
        for block in self.blocks:
            x = block(x, tokens.permute(0, 2, 1), dist, present, dist_scale)
        x = self.norm(x).permute(0, 2, 1, 3)  # (B,L,N,H)
        return self.head(x)  # (B,L,N,V)

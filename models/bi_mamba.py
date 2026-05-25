from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from mamba_ssm import Mamba

    _HAS_MAMBA = True
except ImportError as e:
    Mamba = None
    _HAS_MAMBA = False
    _MAMBA_IMPORT_ERROR = str(e)


class MambaFallback(nn.Module):
    """Depthwise-separable conv mixer when mamba-ssm unavailable."""

    def __init__(self, d_model: int, expand: int = 2, d_state: int = 16):
        super().__init__()
        inner = d_model * expand
        self.in_proj = nn.Linear(d_model, inner * 2)
        self.conv = nn.Conv1d(inner, inner, kernel_size=4, padding=3, groups=inner)
        self.out_proj = nn.Linear(inner, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.in_proj(x).chunk(2, dim=-1)
        y = self.conv(u.transpose(1, 2))[:, :, : x.size(1)].transpose(1, 2)
        return self.out_proj(y * F.silu(v))


def _make_mamba_block(d_model: int, d_state: int, expand: int) -> nn.Module:
    if _HAS_MAMBA and Mamba is not None:
        return Mamba(d_model=d_model, d_state=d_state, expand=expand)
    return MambaFallback(d_model, expand=expand, d_state=d_state)


class MambaResidualBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = _make_mamba_block(d_model, d_state, expand)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.mamba(self.norm(x)))


class BiMambaTemporal(nn.Module):
    """
    Bidirectional Mamba: forward scan + backward scan + fusion.
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int = 4,
        d_state: int = 16,
        expand: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        if not _HAS_MAMBA:
            print(f"WARNING: mamba-ssm not found ({_MAMBA_IMPORT_ERROR}). Using fallback mixer.")
        self.fwd_layers = nn.ModuleList(
            [MambaResidualBlock(d_model, d_state, expand, dropout) for _ in range(n_layers)]
        )
        self.bwd_layers = nn.ModuleList(
            [MambaResidualBlock(d_model, d_state, expand, dropout) for _ in range(n_layers)]
        )
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fwd = x
        for layer in self.fwd_layers:
            fwd = layer(fwd)
        bwd_in = torch.flip(x, dims=[1])
        bwd = bwd_in
        for layer in self.bwd_layers:
            bwd = layer(bwd)
        bwd = torch.flip(bwd, dims=[1])
        seq = self.fusion(torch.cat([fwd, bwd], dim=-1))
        b, t, d = seq.shape
        q = self.query.expand(b, -1, -1)
        attn = torch.matmul(q, seq.transpose(1, 2)) / math.sqrt(d)
        attn = F.softmax(attn, dim=-1)
        pooled = torch.matmul(attn, seq).squeeze(1)
        return pooled, seq

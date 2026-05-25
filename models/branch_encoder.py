from __future__ import annotations

import torch
import torch.nn as nn

from .gcn_encoder import GCNEncoder
from .transformer_encoder import TemporalTransformerEncoder


class BranchEncoder(nn.Module):
    """Per-branch encoder with selectable backbone."""

    def __init__(
        self,
        num_joints: int,
        motion_channels: int,
        d_branch: int,
        encoder_type: str = "transformer",
        num_layers: int = 2,
        nhead: int = 4,
        dropout: float = 0.1,
        gcn_hidden: int = 128,
    ):
        super().__init__()
        self.num_joints = max(num_joints, 1)
        self.motion_channels = motion_channels
        in_dim = self.num_joints * motion_channels
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_branch),
            nn.LayerNorm(d_branch),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        encoder_type = encoder_type.lower()
        if encoder_type == "gcn":
            self.encoder = GCNEncoder(
                num_joints=self.num_joints,
                in_channels=motion_channels,
                hidden_dim=gcn_hidden,
                out_dim=d_branch,
                num_layers=num_layers,
                dropout=dropout,
            )
            self._use_gcn = True
        else:
            self.encoder = TemporalTransformerEncoder(
                d_model=d_branch,
                nhead=nhead,
                num_layers=num_layers,
                dropout=dropout,
            )
            self._use_gcn = False
        self.out_norm = nn.LayerNorm(d_branch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(2) == 0:
            return x.new_zeros(x.size(0), x.size(1), self.in_proj[0].out_features)
        if x.size(2) != self.num_joints:
            if x.size(2) < self.num_joints:
                pad = x.new_zeros(x.size(0), x.size(1), self.num_joints - x.size(2), x.size(3))
                x = torch.cat([x, pad], dim=2)
            else:
                x = x[:, :, : self.num_joints, :]
        if self._use_gcn:
            tok = self.encoder(x)
        else:
            b, t, v, c = x.shape
            tok = self.in_proj(x.reshape(b, t, -1))
            tok = self.encoder(tok)
        return self.out_norm(tok)

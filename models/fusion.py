from __future__ import annotations

import torch
import torch.nn as nn


class CrossBranchFusion(nn.Module):
    def __init__(self, d_branch: int, d_fused: int, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        self.branch_embed = nn.Parameter(torch.randn(4, d_branch) * 0.02)
        self.attn = nn.MultiheadAttention(d_branch, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_branch, d_fused),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_fused, d_fused),
        )
        self.norm = nn.LayerNorm(d_fused)

    def forward(self, branch_seqs: list[torch.Tensor], branch_mask: torch.Tensor) -> torch.Tensor:
        b, t, d = branch_seqs[0].shape
        stacked = torch.stack([s + self.branch_embed[i] for i, s in enumerate(branch_seqs)], dim=2)
        flat = stacked.reshape(b * t, 4, d)
        pad_mask = (branch_mask <= 0.5).unsqueeze(1).expand(-1, t, -1).reshape(b * t, 4)
        query = flat.mean(dim=1, keepdim=True)
        fused, _ = self.attn(query, flat, flat, key_padding_mask=pad_mask)
        fused = fused.squeeze(1).view(b, t, d)
        return self.norm(self.ffn(fused))

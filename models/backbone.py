from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .bi_mamba import BiMambaTemporal
from .branch_encoder import BranchEncoder
from .fusion import CrossBranchFusion
from .motion import encode_motion_pva
from .partition import JointConfig, normalize_part, split_skeleton


@dataclass
class ModelConfig:
    joints: JointConfig
    encoder_type: str = "transformer"
    d_branch: int = 128
    d_fused: int = 256
    embed_dim: int = 512
    mamba_layers: int = 4
    d_state: int = 16
    mamba_expand: int = 2
    branch_layers: int = 2
    nhead: int = 4
    dropout: float = 0.1
    use_motion_pva: bool = True
    gcn_hidden: int = 128

    @property
    def motion_channels(self) -> int:
        return self.joints.coord_dim * 3 if self.use_motion_pva else self.joints.coord_dim


class HSPMBackbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        j = cfg.joints
        mc = cfg.motion_channels
        enc_kw = dict(
            motion_channels=mc,
            d_branch=cfg.d_branch,
            encoder_type=cfg.encoder_type,
            num_layers=cfg.branch_layers,
            nhead=cfg.nhead,
            dropout=cfg.dropout,
            gcn_hidden=cfg.gcn_hidden,
        )
        lh_n = j.left_hand[1] - j.left_hand[0]
        rh_n = j.right_hand[1] - j.right_hand[0]
        face_n = j.face[1] - j.face[0]
        body_n = j.body[1] - j.body[0]
        self.left_enc = BranchEncoder(max(lh_n, 1), **enc_kw)
        self.right_enc = BranchEncoder(max(rh_n, 1), **enc_kw)
        self.face_enc = BranchEncoder(max(face_n, 1), **enc_kw)
        self.body_enc = BranchEncoder(max(body_n, 1), **enc_kw)
        self.fusion = CrossBranchFusion(cfg.d_branch, cfg.d_fused, cfg.nhead, cfg.dropout)
        self.bi_mamba = BiMambaTemporal(
            cfg.d_fused, cfg.mamba_layers, cfg.d_state, cfg.mamba_expand, cfg.dropout
        )
        self.to_embed = nn.Sequential(
            nn.Linear(cfg.d_fused, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
        )

    def _motion(self, x: torch.Tensor) -> torch.Tensor:
        return encode_motion_pva(x) if self.cfg.use_motion_pva else x

    def forward(
        self, skeleton: torch.Tensor, return_sequence: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        parts = split_skeleton(skeleton, self.cfg.joints)
        seqs = [
            self.left_enc(normalize_part(self._motion(parts.left_hand), "left_hand")),
            self.right_enc(normalize_part(self._motion(parts.right_hand), "right_hand")),
            self.face_enc(self._motion(parts.face)),
            self.body_enc(normalize_part(self._motion(parts.body), "body")),
        ]
        fused = self.fusion(seqs, parts.mask)
        emb, seq = self.bi_mamba(fused)
        emb = self.to_embed(emb)
        seq_out = self.to_embed(seq) if return_sequence else None
        return emb, seq_out

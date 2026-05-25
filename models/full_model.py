from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from utils.long_tail import PrototypeMemoryBank

from .backbone import HSPMBackbone, ModelConfig
from .heads import ClassificationHead, ContrastiveHead
from .partition import JointConfig


class HSPMSLRModel(nn.Module):
    def __init__(
        self,
        num_classes: int,
        cfg: ModelConfig,
        proj_dim: int = 256,
        use_prototype: bool = True,
        proto_momentum: float = 0.9,
    ):
        super().__init__()
        self.cfg = cfg
        self.backbone = HSPMBackbone(cfg)
        self.contrastive = ContrastiveHead(cfg.embed_dim, proj_dim)
        self.classifier = ClassificationHead(cfg.embed_dim, num_classes)
        self.use_prototype = use_prototype
        if use_prototype:
            self.prototype_bank = PrototypeMemoryBank(num_classes, cfg.embed_dim, proto_momentum)
        else:
            self.prototype_bank = None

    def encode(self, skeleton: torch.Tensor, return_sequence: bool = False):
        return self.backbone(skeleton, return_sequence=return_sequence)

    def forward(
        self,
        skeleton: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        update_proto: bool = False,
    ) -> dict[str, torch.Tensor]:
        emb, seq = self.backbone(skeleton, return_sequence=False)
        z = self.contrastive(emb)
        logits = self.classifier(emb)
        out = {"embedding": emb, "contrastive": z, "logits": logits, "sequence": seq}
        if self.prototype_bank is not None:
            out["proto_logits"] = self.prototype_bank.similarity_logits(emb)
            if update_proto and labels is not None:
                self.prototype_bank.update(emb, labels)
        return out


def build_model_from_config(cfg: dict[str, Any], num_classes: int) -> HSPMSLRModel:
    joints = JointConfig.from_dict(cfg["joints"])
    mcfg = ModelConfig(
        joints=joints,
        encoder_type=cfg["model"].get("encoder_type", "transformer"),
        d_branch=int(cfg["model"]["d_branch"]),
        d_fused=int(cfg["model"]["d_fused"]),
        embed_dim=int(cfg["model"]["embed_dim"]),
        mamba_layers=int(cfg["model"]["mamba_layers"]),
        d_state=int(cfg["model"]["d_state"]),
        mamba_expand=int(cfg["model"].get("mamba_expand", 2)),
        branch_layers=int(cfg["model"]["branch_layers"]),
        nhead=int(cfg["model"]["nhead"]),
        dropout=float(cfg["model"]["dropout"]),
        use_motion_pva=bool(cfg["model"].get("use_motion_pva", True)),
        gcn_hidden=int(cfg["model"].get("gcn_hidden", 128)),
    )
    lt = cfg.get("long_tail", {})
    return HSPMSLRModel(
        num_classes=num_classes,
        cfg=mcfg,
        proj_dim=int(cfg["model"].get("proj_dim", 256)),
        use_prototype=bool(lt.get("use_prototype_memory", True)),
        proto_momentum=float(lt.get("proto_momentum", 0.9)),
    )

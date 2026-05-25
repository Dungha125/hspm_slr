from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeMemoryBank(nn.Module):
    """Class prototype memory for long-tail recognition."""

    def __init__(self, num_classes: int, embed_dim: int, momentum: float = 0.9):
        super().__init__()
        self.num_classes = num_classes
        self.momentum = momentum
        self.register_buffer("prototypes", torch.zeros(num_classes, embed_dim))
        self.register_buffer("counts", torch.zeros(num_classes))

    @torch.no_grad()
    def update(self, embeddings: torch.Tensor, labels: torch.Tensor) -> None:
        emb = F.normalize(embeddings.detach(), dim=-1)
        for c in labels.unique():
            c = int(c.item())
            mask = labels == c
            proto = emb[mask].mean(dim=0)
            if self.counts[c] == 0:
                self.prototypes[c] = proto
            else:
                self.prototypes[c] = self.momentum * self.prototypes[c] + (1 - self.momentum) * proto
            self.counts[c] += mask.sum()

    def similarity_logits(self, embeddings: torch.Tensor, scale: float = 30.0) -> torch.Tensor:
        emb = F.normalize(embeddings, dim=-1)
        proto = F.normalize(self.prototypes, dim=-1)
        return scale * emb @ proto.t()

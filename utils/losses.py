from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class ClassBalancedLoss(nn.Module):
    """Effective number of samples (Cui et al., 2019)."""

    def __init__(
        self,
        samples_per_class: list[int],
        beta: float = 0.9999,
        label_smoothing: float = 0.0,
        num_classes: int | None = None,
    ):
        super().__init__()
        samples = torch.tensor(samples_per_class, dtype=torch.float32)
        effective = 1.0 - torch.pow(beta, samples)
        weights = (1.0 - beta) / effective.clamp_min(1e-8)
        weights = weights / weights.sum() * len(weights)
        self.register_buffer("weight", weights)
        self.ce = nn.CrossEntropyLoss(weight=self.weight, label_smoothing=float(label_smoothing))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.ce(logits, targets)


class LogitAdjustedLoss(nn.Module):
    def __init__(self, class_freq: list[int], tau: float = 1.0):
        super().__init__()
        freq = torch.tensor(class_freq, dtype=torch.float32)
        prior = freq / freq.sum()
        self.register_buffer("adjustment", tau * torch.log(prior.clamp_min(1e-8)))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits + self.adjustment, targets)


def supervised_contrastive_loss(
    z: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Supervised contrastive (Khosla et al.)."""
    z = F.normalize(z, dim=-1)
    sim = torch.matmul(z, z.t()) / temperature
    labels = labels.view(-1, 1)
    mask_pos = torch.eq(labels, labels.t()).float()
    logits_mask = torch.ones_like(mask_pos) - torch.eye(z.size(0), device=z.device)
    mask_pos = mask_pos * logits_mask
    exp_sim = torch.exp(sim) * logits_mask
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
    mean_log_prob_pos = (mask_pos * log_prob).sum(dim=1) / mask_pos.sum(dim=1).clamp_min(1.0)
    return -mean_log_prob_pos.mean()


def infonce_loss(z_i: torch.Tensor, z_j: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    z_i = F.normalize(z_i, dim=-1)
    z_j = F.normalize(z_j, dim=-1)
    logits = torch.matmul(z_i, z_j.t()) / temperature
    labels = torch.arange(z_i.size(0), device=z_i.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

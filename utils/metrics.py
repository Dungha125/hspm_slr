from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score


def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 1) -> float:
    if logits.numel() == 0:
        return 0.0
    _, pred = logits.topk(k, dim=1)
    correct = pred.eq(targets.view(-1, 1).expand_as(pred))
    return correct[:, :k].any(dim=1).float().mean().item()


def compute_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
    topk: Sequence[int] = (1, 5),
) -> dict[str, float]:
    logits_t = torch.from_numpy(logits)
    targets_t = torch.from_numpy(targets).long()
    out: dict[str, float] = {}
    for k in topk:
        if k <= logits.shape[1]:
            out[f"top{k}"] = topk_accuracy(logits_t, targets_t, k=k)
    preds = logits.argmax(axis=1)
    out["macro_f1"] = float(f1_score(targets, preds, average="macro", zero_division=0))
    out["confusion_matrix"] = confusion_matrix(targets, preds, labels=list(range(num_classes)))
    return out

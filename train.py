#!/usr/bin/env python3
"""Fine-tuning / classification training for HSPM-SLR."""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from datasets.factory import prepare_dataloaders
from models import build_model_from_config
from trainers import FinetuneTrainer
from utils.config import load_config
from utils.losses import ClassBalancedLoss, FocalLoss, LogitAdjustedLoss


def build_criterion(cfg: dict, samples_per_class: list[int]) -> nn.Module:
    lt = cfg.get("long_tail", {})
    fcfg = cfg.get("finetune", {})
    loss_name = lt.get("loss", "ce") if lt.get("enabled", True) else "ce"
    label_smoothing = float(fcfg.get("label_smoothing", lt.get("label_smoothing", 0.0)))
    if loss_name == "focal":
        return FocalLoss(gamma=float(lt.get("focal_gamma", 2.0)))
    if loss_name == "class_balanced":
        return ClassBalancedLoss(
            samples_per_class,
            beta=float(lt.get("cb_beta", 0.9999)),
            label_smoothing=label_smoothing,
        )
    if loss_name == "logit_adjust":
        return LogitAdjustedLoss(samples_per_class)
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--pretrained", type=str, default=None, help="Load backbone from pretrain checkpoint")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    set_seed(int(cfg["train"].get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    (train_loader, val_loader, test_loader), label2id, samples_per_class = prepare_dataloaders(cfg)
    model = build_model_from_config(cfg, len(label2id)).to(device)

    if args.pretrained:
        ckpt = torch.load(args.pretrained, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        print(f"Loaded pretrained weights from {args.pretrained}")

    criterion = build_criterion(cfg, samples_per_class)
    trainer = FinetuneTrainer(
        model, cfg, label2id, device, train_loader, val_loader, test_loader, criterion
    )
    resume = Path(args.resume) if args.resume else None
    best = trainer.fit(resume=resume)
    print("Best checkpoint:", best)


if __name__ == "__main__":
    main()

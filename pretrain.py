#!/usr/bin/env python3
"""Contrastive pretraining for HSPM-SLR."""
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
from trainers import PretrainTrainer
from utils.config import load_config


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
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    cfg["pretrain"]["enabled"] = True
    set_seed(int(cfg["train"].get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    (train_loader, val_loader, test_loader), label2id, _ = prepare_dataloaders(cfg, two_views=True)
    model = build_model_from_config(cfg, len(label2id)).to(device)
    trainer = PretrainTrainer(
        model, cfg, label2id, device, train_loader, val_loader, test_loader, nn.CrossEntropyLoss()
    )
    resume = Path(args.resume) if args.resume else None
    best = trainer.fit(resume=resume)
    print("Pretrain best checkpoint:", best)


if __name__ == "__main__":
    main()

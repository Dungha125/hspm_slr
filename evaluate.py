#!/usr/bin/env python3
"""Evaluate HSPM-SLR on test split."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from datasets.factory import prepare_dataloaders
from models import build_model_from_config
from trainers import FinetuneTrainer
from utils.checkpoint import load_checkpoint
from utils.config import load_config
from utils.losses import ClassBalancedLoss
from utils.visualization import plot_confusion_matrix, plot_tsne


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="logs/eval")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (_, _, test_loader), label2id, samples = prepare_dataloaders(cfg)
    model = build_model_from_config(cfg, len(label2id))
    load_checkpoint(Path(args.checkpoint), model, device=device)
    id2label = {v: k for k, v in label2id.items()}
    trainer = FinetuneTrainer(
        model, cfg, label2id, device,
        test_loader, test_loader, test_loader,
        ClassBalancedLoss(samples),
    )
    metrics = trainer.evaluate(test_loader)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print("Top-1:", metrics.get("top1", 0))
    print("Top-5:", metrics.get("top5", 0))
    print("Macro-F1:", metrics["macro_f1"])
    names = [id2label[i] for i in range(len(label2id))]
    plot_confusion_matrix(metrics["confusion_matrix"], names, out / "confusion_matrix.png")
    plot_tsne(metrics["embeddings"], metrics["labels"], out / "tsne.png")
    print("Saved plots to", out)


if __name__ == "__main__":
    main()

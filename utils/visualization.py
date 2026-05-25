from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.manifold import TSNE


def plot_training_curves(history_path: Path, out_path: Path) -> None:
    import json

    steps, losses, accs = [], [], []
    with open(history_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            steps.append(row.get("step", len(steps)))
            losses.append(row.get("loss", row.get("train_loss", 0)))
            if "val_top1" in row:
                accs.append(row["val_top1"])
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(steps, losses, label="loss", color="tab:blue")
    ax1.set_ylabel("loss")
    if accs:
        ax2 = ax1.twinx()
        ax2.plot(steps[: len(accs)], accs, label="val_top1", color="tab:orange")
        ax2.set_ylabel("accuracy")
    ax1.set_xlabel("step")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str] | None, out_path: Path) -> None:
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=False, fmt="d", cmap="Blues")
    if class_names and len(class_names) <= 50:
        plt.xticks(np.arange(len(class_names)) + 0.5, class_names, rotation=90, fontsize=6)
        plt.yticks(np.arange(len(class_names)) + 0.5, class_names, rotation=0, fontsize=6)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_tsne(embeddings: torch.Tensor | np.ndarray, labels: np.ndarray, out_path: Path) -> None:
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.detach().cpu().numpy()
    n = min(2000, len(embeddings))
    idx = np.random.choice(len(embeddings), n, replace=False)
    z = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto").fit_transform(embeddings[idx])
    plt.figure(figsize=(8, 6))
    plt.scatter(z[:, 0], z[:, 1], c=labels[idx], cmap="tab20", s=8, alpha=0.7)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()

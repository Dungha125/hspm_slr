#!/usr/bin/env python3
"""Inference on a single skeleton .npy file or directory."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from datasets.base import align_skeleton
from models import build_model_from_config
from utils.config import load_config


@torch.no_grad()
def predict(model, skeleton: np.ndarray, device: torch.device, topk: int = 5):
    x = torch.from_numpy(skeleton).unsqueeze(0).to(device)
    out = model(x)
    logits = out["logits"]
    if "proto_logits" in out:
        logits = logits + 0.3 * out["proto_logits"]
    prob = torch.softmax(logits, dim=-1)
    k = min(topk, prob.size(-1))
    vals, idx = prob.topk(k, dim=-1)
    return idx[0].cpu().tolist(), vals[0].cpu().tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--input", type=str, required=True, help=".npy file or folder")
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    label2id = ckpt["label2id"]
    id2label = {v: k for k, v in label2id.items()}
    model = build_model_from_config(ckpt.get("cfg", cfg), len(label2id))
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval().to(device)

    inp = Path(args.input)
    files = [inp] if inp.is_file() else sorted(inp.glob("*.npy"))
    joints = cfg["joints"]
    for f in files:
        sk = np.load(f)
        sk = align_skeleton(sk, int(cfg["data"]["num_frames"]), int(joints["total"]), int(joints.get("coord_dim", 3)))
        idx, scores = predict(model, sk, device, args.topk)
        preds = [{"label": id2label[i], "score": float(s)} for i, s in zip(idx, scores)]
        print(json.dumps({"file": str(f), "predictions": preds}, ensure_ascii=False))


if __name__ == "__main__":
    main()

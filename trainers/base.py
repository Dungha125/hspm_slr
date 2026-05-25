from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.ema import ModelEMA
from utils.logging import RunLogger
from utils.metrics import compute_metrics


class TrainerBase:
    def __init__(
        self,
        model: nn.Module,
        cfg: dict[str, Any],
        label2id: dict[str, int],
        device: torch.device,
        train_loader,
        val_loader,
        test_loader,
        criterion: nn.Module,
        id2label: Optional[dict[int, str]] = None,
    ):
        self.model = model.to(device)
        self.cfg = cfg
        self.label2id = label2id
        self.id2label = id2label or {v: k for k, v in label2id.items()}
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.criterion = criterion
        tcfg = cfg["train"]
        self.epochs = int(tcfg["epochs"])
        self.grad_accum = int(tcfg.get("grad_accum", 1))
        self.grad_clip = float(tcfg.get("grad_clip", 1.0))
        self.amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
        self.scaler = GradScaler(enabled=self.amp)
        self.early_stop = int(tcfg.get("early_stop_patience", 15))
        self.ckpt_dir = Path(cfg["logging"]["checkpoint_dir"])
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.optimizer = self._build_optimizer(tcfg)
        warmup = int(tcfg.get("warmup_epochs", 5))
        steps_per_epoch = max(1, len(train_loader) // self.grad_accum)
        total_steps = self.epochs * steps_per_epoch
        warmup_steps = warmup * steps_per_epoch
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[
                LinearLR(self.optimizer, start_factor=0.01, total_iters=max(1, warmup_steps)),
                CosineAnnealingLR(self.optimizer, T_max=max(1, total_steps - warmup_steps)),
            ],
            milestones=[max(1, warmup_steps)],
        )
        ema_decay = float(tcfg.get("ema_decay", 0.999))
        self.ema = ModelEMA(self.model, ema_decay) if ema_decay > 0 else None
        self.logger = RunLogger(
            Path(cfg["logging"]["log_dir"]),
            use_wandb=bool(cfg["logging"].get("use_wandb", False)),
            project=cfg["logging"].get("wandb_project", "hspm-slr"),
            name=cfg.get("project_name", "run"),
        )
        self.best_metric = 0.0
        self.patience_counter = 0
        self.start_epoch = 1
        self.proto_weight = float(cfg.get("long_tail", {}).get("proto_weight", 0.0))

    def _build_optimizer(self, tcfg: dict) -> AdamW:
        lr = float(tcfg["lr"])
        wd = float(tcfg["weight_decay"])
        if not tcfg.get("differential_lr", False):
            return AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        backbone_lr = lr * float(tcfg.get("backbone_lr_scale", 0.1))
        head_params = list(self.model.classifier.parameters()) + list(self.model.contrastive.parameters())
        backbone_params = list(self.model.backbone.parameters())
        return AdamW(
            [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=wd,
        )

    def train_epoch(self, epoch: int) -> float:
        raise NotImplementedError


    @torch.no_grad()
    def evaluate(self, loader, model: Optional[nn.Module] = None) -> dict[str, Any]:
        model = model or self.model
        model.eval()
        all_logits, all_labels, all_emb = [], [], []
        for batch in loader:
            sk, y = self._get_batch(batch)
            out = model(sk, labels=y)
            logits = out["logits"]
            if "proto_logits" in out and self.proto_weight > 0:
                logits = logits + self.proto_weight * out["proto_logits"]
            all_logits.append(logits.cpu().numpy())
            all_labels.append(y.cpu().numpy())
            all_emb.append(out["embedding"].cpu())
        logits_np = np.concatenate(all_logits, axis=0)
        labels_np = np.concatenate(all_labels, axis=0)
        emb = torch.cat(all_emb, dim=0)
        metrics = compute_metrics(
            logits_np,
            labels_np,
            num_classes=len(self.label2id),
            topk=self.cfg.get("eval", {}).get("topk", [1, 5]),
        )
        metrics["embeddings"] = emb
        metrics["labels"] = labels_np
        return metrics

    def _get_batch(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        if "skeleton" in batch:
            sk = batch["skeleton"].to(self.device)
        else:
            sk = batch["view_a"].to(self.device)
        y = batch["label"].to(self.device)
        return sk, y

    def fit(self, resume: Optional[Path] = None) -> Path:
        if resume and resume.is_file():
            ckpt = load_checkpoint(resume, self.model, self.optimizer, self.scheduler, self.ema, self.device)
            self.start_epoch = ckpt.get("epoch", 0) + 1
            self.best_metric = ckpt.get("best_metric", 0.0)
            print(f"Resumed from {resume} epoch {self.start_epoch}")

        for epoch in range(self.start_epoch, self.epochs + 1):
            loss = self.train_epoch(epoch)
            eval_model = self.ema.ema if self.ema is not None else self.model
            if len(self.val_loader) == 0:
                val_m = {"top1": 0.0, "macro_f1": 0.0}
            else:
                val_m = self.evaluate(self.val_loader, eval_model)
            top1 = val_m.get("top1", 0.0)
            self.logger.log({"train_loss": loss, "val_top1": top1, "val_macro_f1": val_m["macro_f1"]}, step=epoch)

            if top1 >= self.best_metric:
                self.best_metric = top1
                self.patience_counter = 0
                self._save("best.pt", epoch)
            else:
                self.patience_counter += 1

            if epoch % int(self.cfg["logging"].get("save_every", 5)) == 0:
                self._save(f"epoch_{epoch}.pt", epoch)

            print(f"Epoch {epoch}/{self.epochs} loss={loss:.4f} val_top1={top1*100:.2f}%")
            if self.patience_counter >= self.early_stop:
                print("Early stopping.")
                break

        self.logger.finish()
        return self.ckpt_dir / "best.pt"

    def _save(self, name: str, epoch: int) -> None:
        save_checkpoint(
            self.ckpt_dir / name,
            self.model,
            self.optimizer,
            self.scheduler,
            epoch,
            self.best_metric,
            self.cfg,
            self.label2id,
            self.ema.state_dict() if self.ema else None,
        )

    def _backward_step(self, loss: torch.Tensor) -> None:
        if self.amp:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def _optimizer_step(self) -> None:
        if self.amp:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        if self.ema:
            self.ema.update(self.model)

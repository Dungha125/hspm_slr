from __future__ import annotations

import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils.losses import infonce_loss, supervised_contrastive_loss

from .base import TrainerBase


class PretrainTrainer(TrainerBase):
    """Contrastive pretraining with two augmented views."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.epochs = int(self.cfg.get("pretrain", {}).get("epochs", self.epochs))

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        pcfg = self.cfg["pretrain"]
        temperature = float(pcfg["temperature"])
        sup = bool(pcfg.get("supervised_contrastive", True))
        self_sup = bool(pcfg.get("self_supervised", False))
        cls_w = float(pcfg.get("classifier_weight", 0.0))
        sup_w = float(pcfg.get("supervised_weight", 0.5))
        update_proto = bool(pcfg.get("update_proto", True))
        total_loss = 0.0
        n = 0
        pbar = tqdm(self.train_loader, desc=f"Pretrain E{epoch}")
        self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(pbar, 1):
            va = batch["view_a"].to(self.device)
            vb = batch["view_b"].to(self.device)
            y = batch["label"].to(self.device)

            with torch.cuda.amp.autocast(enabled=self.amp):
                out_a = self.model(va, labels=y, update_proto=update_proto)
                zb = self.model(vb)["contrastive"]
                za = out_a["contrastive"]
                loss = infonce_loss(za, zb, temperature)
                if sup and not self_sup:
                    loss = loss + sup_w * supervised_contrastive_loss(za, y, temperature)
                if cls_w > 0:
                    loss = loss + cls_w * F.cross_entropy(out_a["logits"], y)
                loss = loss / self.grad_accum

            self._backward_step(loss)
            if step % self.grad_accum == 0:
                self._optimizer_step()

            total_loss += loss.item() * self.grad_accum
            n += 1
            pbar.set_postfix(loss=f"{loss.item() * self.grad_accum:.4f}")

        if n % self.grad_accum != 0:
            self._optimizer_step()
        return total_loss / max(n, 1)

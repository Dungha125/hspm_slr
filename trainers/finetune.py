from __future__ import annotations

import torch
from tqdm import tqdm

from utils.losses import supervised_contrastive_loss

from .base import TrainerBase


class FinetuneTrainer(TrainerBase):
    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        fcfg = self.cfg.get("finetune", {})
        contrastive_w = float(fcfg.get("contrastive_weight", 0.0))
        temperature = float(fcfg.get("temperature", self.cfg.get("pretrain", {}).get("temperature", 0.07)))
        total_loss = 0.0
        n = 0
        pbar = tqdm(self.train_loader, desc=f"Finetune E{epoch}")
        self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(pbar, 1):
            sk, y = self._get_batch(batch)
            with torch.cuda.amp.autocast(enabled=self.amp):
                out = self.model(sk, labels=y, update_proto=True)
                loss = self.criterion(out["logits"], y)
                if "proto_logits" in out and self.proto_weight > 0:
                    loss = loss + self.proto_weight * self.criterion(out["proto_logits"], y)
                if contrastive_w > 0:
                    loss = loss + contrastive_w * supervised_contrastive_loss(
                        out["contrastive"], y, temperature,
                    )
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

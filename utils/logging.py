from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


class RunLogger:
    def __init__(self, log_dir: Path, use_wandb: bool = False, project: str = "hspm-slr", name: str = "run"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.log_dir / "history.jsonl"
        self.use_wandb = use_wandb
        self.wandb = None
        if use_wandb:
            try:
                import wandb

                wandb.init(project=project, name=name, dir=str(self.log_dir))
                self.wandb = wandb
            except Exception as e:
                print(f"wandb disabled: {e}")
                self.use_wandb = False

    def log(self, metrics: dict[str, Any], step: int) -> None:
        row = {"step": step, **metrics}
        with open(self.history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if self.use_wandb and self.wandb is not None:
            self.wandb.log(metrics, step=step)

    def finish(self) -> None:
        if self.use_wandb and self.wandb is not None:
            self.wandb.finish()

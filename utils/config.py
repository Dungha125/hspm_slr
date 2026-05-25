from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base_name = cfg.pop("_base_", None)
    if base_name:
        base_path = path.parent / base_name
        if not base_path.is_file() and isinstance(base_name, str):
            base_path = path.parent / Path(base_name).name
        base_cfg = load_config(base_path) if base_path.is_file() else {}
        cfg = _deep_merge(base_cfg, cfg)
    return cfg


def cfg_get(cfg: dict, *keys: str, default: Any = None) -> Any:
    cur = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

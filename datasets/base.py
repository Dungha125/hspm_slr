from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset


def load_samples_from_csv(
    csv_path: Path,
    skeleton_root: Path,
    video_col: str = "video",
    label_col: str = "label",
    skip_missing: bool = True,
) -> tuple[list[str], list[str], list[Path]]:
    df = pd.read_csv(csv_path)
    df.columns = [c.lower() for c in df.columns]
    vcol = video_col.lower() if video_col.lower() in df.columns else df.columns[0]
    lcol = label_col.lower() if label_col.lower() in df.columns else df.columns[-1]
    videos, labels, paths = [], [], []
    for v, lab in zip(df[vcol].astype(str), df[lcol].astype(str)):
        p = skeleton_root / f"{v}.npy"
        if not p.is_file():
            p = skeleton_root / f"{Path(v).stem}.npy"
        if skip_missing and not p.is_file():
            continue
        videos.append(v)
        labels.append(lab)
        paths.append(p)
    return videos, labels, paths


def align_skeleton(
    sk: np.ndarray,
    num_frames: int,
    num_joints: int,
    coord_dim: int = 3,
) -> np.ndarray:
    t, v, c = sk.shape
    if t < num_frames:
        sk = np.concatenate([sk, np.repeat(sk[-1:], num_frames - t, axis=0)], axis=0)
    elif t > num_frames:
        idx = np.linspace(0, t -  1, num_frames).astype(int)
        sk = sk[idx]
    if v > num_joints:
        sk = sk[:, :num_joints, :coord_dim]
    elif v < num_joints:
        pad = np.zeros((num_frames, num_joints - v, c), dtype=sk.dtype)
        sk = np.concatenate([sk, pad], axis=1)
    if sk.shape[2] > coord_dim:
        sk = sk[:, :, :coord_dim]
    elif sk.shape[2] < coord_dim:
        pad = np.zeros((num_frames, num_joints, coord_dim - sk.shape[2]), dtype=sk.dtype)
        sk = np.concatenate([sk, pad], axis=2)
    return sk.astype(np.float32)


class SkeletonDatasetBase(Dataset):
    def __init__(
        self,
        paths: list[Path],
        label_ids: list[int],
        label_texts: list[str],
        num_frames: int,
        num_joints: int,
        coord_dim: int = 3,
        augment: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        return_two_views: bool = False,
    ):
        self.paths = paths
        self.label_ids = label_ids
        self.label_texts = label_texts
        self.num_frames = num_frames
        self.num_joints = num_joints
        self.coord_dim = coord_dim
        self.augment = augment
        self.return_two_views = return_two_views

    def __len__(self) -> int:
        return len(self.paths)

    def _load(self, path: Path) -> np.ndarray:
        sk = np.load(path)
        return align_skeleton(sk, self.num_frames, self.num_joints, self.coord_dim)

    def __getitem__(self, idx: int) -> dict:
        sk = self._load(self.paths[idx])
        item = {
            "label": self.label_ids[idx],
            "label_text": self.label_texts[idx],
        }
        if self.return_two_views and self.augment is not None:
            item["view_a"] = torch.from_numpy(self.augment(sk, view_id=0))
            item["view_b"] = torch.from_numpy(self.augment(sk, view_id=1))
        else:
            if self.augment is not None:
                sk = self.augment(sk)
            item["skeleton"] = torch.from_numpy(sk)
        return item


def stratified_split(
    labels: list[int],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    min_val: int = 1,
    min_test: int = 1,
) -> tuple[list[int], list[int], list[int]]:
    """Per-class split; guarantees at least one val/test sample when class size allows."""
    rng = np.random.default_rng(seed)
    labels_arr = np.array(labels)
    train_idx, val_idx, test_idx = [], [], []
    for c in np.unique(labels_arr):
        idx = np.where(labels_arr == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        if n <= 1:
            train_idx.extend(idx.tolist())
            continue
        if n == 2:
            val_idx.append(int(idx[0]))
            train_idx.append(int(idx[1]))
            continue
        n_test = max(min_test, int(n * test_ratio)) if test_ratio > 0 else 0
        n_val = max(min_val, int(n * val_ratio)) if val_ratio > 0 else 0
        n_test = min(n_test, n - 2)
        n_val = min(n_val, n - n_test - 1)
        test_idx.extend(idx[:n_test].tolist())
        val_idx.extend(idx[n_test : n_test + n_val].tolist())
        train_idx.extend(idx[n_test + n_val :].tolist())
    return train_idx, val_idx, test_idx


def build_dataloaders(
    dataset: Dataset,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    batch_size: int,
    num_workers: int,
    return_two_views: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    collate_fn = _collate_two_views if return_two_views else None
    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        Subset(dataset, test_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader, test_loader


def _collate_two_views(batch: list[dict]) -> dict:
    return {
        "view_a": torch.stack([b["view_a"] for b in batch]),
        "view_b": torch.stack([b["view_b"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        "label_text": [b["label_text"] for b in batch],
    }

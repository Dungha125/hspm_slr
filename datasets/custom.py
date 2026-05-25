from __future__ import annotations

from pathlib import Path
from typing import Optional

from .augmentations import SkeletonAugmentor
from .base import SkeletonDatasetBase, load_samples_from_csv


class CustomSkeletonDataset(SkeletonDatasetBase):
    """Generic CSV + .npy skeleton dataset."""

    @classmethod
    def from_csv(
        cls,
        csv_path: Path,
        skeleton_root: Path,
        label2id: dict[str, int],
        num_frames: int,
        num_joints: int,
        coord_dim: int = 3,
        video_col: str = "video",
        label_col: str = "label",
        augment: Optional[SkeletonAugmentor] = None,
        return_two_views: bool = False,
        skip_missing: bool = True,
    ) -> "CustomSkeletonDataset":
        videos, labels, paths = load_samples_from_csv(
            csv_path, skeleton_root, video_col, label_col, skip_missing
        )
        ids = [label2id[lab] for lab in labels]
        return cls(
            paths=paths,
            label_ids=ids,
            label_texts=labels,
            num_frames=num_frames,
            num_joints=num_joints,
            coord_dim=coord_dim,
            augment=augment,
            return_two_views=return_two_views,
        )

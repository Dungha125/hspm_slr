from __future__ import annotations

from pathlib import Path
from typing import Optional

from .augmentations import SkeletonAugmentor
from .base import SkeletonDatasetBase, load_samples_from_csv


class MSASLDataset(SkeletonDatasetBase):
    """MS-ASL style loader (67 joints default)."""

    @classmethod
    def from_csv(
        cls,
        csv_path: Path,
        skeleton_root: Path,
        label2id: dict[str, int],
        num_frames: int = 96,
        num_joints: int = 67,
        coord_dim: int = 3,
        augment: Optional[SkeletonAugmentor] = None,
        return_two_views: bool = False,
    ) -> "MSASLDataset":
        videos, labels, paths = load_samples_from_csv(
            csv_path, skeleton_root, video_col="video", label_col="label", skip_missing=True
        )
        if not paths:
            videos, labels, paths = load_samples_from_csv(
                csv_path, skeleton_root, video_col="name", label_col="label", skip_missing=True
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

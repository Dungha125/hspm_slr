from __future__ import annotations



from collections import Counter

from pathlib import Path

from typing import Any



import numpy as np



from .augmentations import AugmentConfig, SkeletonAugmentor

from .base import load_samples_from_csv, stratified_split

from .custom import CustomSkeletonDataset

from .msasl import MSASLDataset

from .wlasl import WLASLDataset





def build_label_mapping(labels: list[str]) -> dict[str, int]:

    uniq = sorted(set(labels))

    return {y: i for i, y in enumerate(uniq)}





def create_dataset_from_config(

    cfg: dict[str, Any],

    label2id: dict[str, int],

    train: bool,

    two_views: bool,

    csv_path: Path | None = None,

):

    dcfg = cfg["data"]

    csv_path = csv_path or Path(dcfg["csv_path"])

    skeleton_root = Path(dcfg["skeleton_root"])

    joints = cfg["joints"]

    acfg = cfg.get("augment", {})

    augment = None

    if train:

        augment = SkeletonAugmentor(

            AugmentConfig(

                temporal_crop=bool(acfg.get("temporal_crop", True)),

                temporal_jitter=bool(acfg.get("temporal_jitter", True)),

                gaussian_noise=float(acfg.get("gaussian_noise", 0.01)),

                joint_mask=float(acfg.get("joint_mask", 0.1)),

                spatial_scale_min=float(acfg.get("spatial_scale", [0.9, 1.1])[0]),

                spatial_scale_max=float(acfg.get("spatial_scale", [0.9, 1.1])[1]),

                rotation_deg=float(acfg.get("rotation_deg", 15)),

                motion_blur=bool(acfg.get("motion_blur", True)),

            ),

            training=True,

        )

    kw = dict(

        csv_path=csv_path,

        skeleton_root=skeleton_root,

        label2id=label2id,

        num_frames=int(dcfg["num_frames"]),

        num_joints=int(joints["total"]),

        coord_dim=int(joints.get("coord_dim", 3)),

        augment=augment,

        return_two_views=two_views,

    )

    name = dcfg.get("dataset", "custom").lower()

    if name == "wlasl":

        return WLASLDataset.from_csv(**kw)

    if name == "msasl":

        return MSASLDataset.from_csv(**kw)

    return CustomSkeletonDataset.from_csv(

        **kw,

        video_col=dcfg.get("video_col", "video"),

        label_col=dcfg.get("label_col", "label"),

    )





def _train_sampler_weights(label_ids: list[int], indices: list[int]) -> list[float]:

    subset_labels = [label_ids[i] for i in indices]

    counts = Counter(subset_labels)

    return [1.0 / counts[label_ids[i]] for i in indices]





def prepare_dataloaders(cfg: dict[str, Any], two_views: bool = False):

    from torch.utils.data import DataLoader, Subset, WeightedRandomSampler



    dcfg = cfg["data"]

    skeleton_root = Path(dcfg["skeleton_root"])

    vcol = dcfg.get("video_col", "video")

    lcol = dcfg.get("label_col", "label")

    split_mode = dcfg.get("split_mode", "random")

    seed = int(dcfg.get("seed", 42))

    val_ratio = float(dcfg.get("val_ratio", 0.1))

    test_ratio = float(dcfg.get("test_ratio", 0.1))



    if split_mode == "official":

        _, train_labels, _ = load_samples_from_csv(

            Path(dcfg["csv_path"]), skeleton_root, vcol, lcol,

        )

        _, test_labels, _ = load_samples_from_csv(

            Path(dcfg["test_csv_path"]), skeleton_root, vcol, lcol,

        )

        label2id = build_label_mapping(train_labels + test_labels)

        train_label_ids = [label2id[l] for l in train_labels]

        train_idx, val_idx, _ = stratified_split(train_label_ids, val_ratio, 0.0, seed)

        test_idx = list(range(len(test_labels)))



        dataset_train = create_dataset_from_config(cfg, label2id, train=True, two_views=two_views)

        dataset_val = create_dataset_from_config(cfg, label2id, train=False, two_views=False)

        dataset_test = create_dataset_from_config(

            cfg, label2id, train=False, two_views=False, csv_path=Path(dcfg["test_csv_path"]),

        )

        eval_for_val = dataset_val

    else:

        _, labels, _ = load_samples_from_csv(Path(dcfg["csv_path"]), skeleton_root, vcol, lcol)

        label2id = build_label_mapping(labels)

        label_ids = [label2id[l] for l in labels]

        train_idx, val_idx, test_idx = stratified_split(label_ids, val_ratio, test_ratio, seed)

        dataset_train = create_dataset_from_config(cfg, label2id, train=True, two_views=two_views)

        eval_for_val = create_dataset_from_config(cfg, label2id, train=False, two_views=False)

        dataset_test = eval_for_val

        train_label_ids = label_ids



    collate_fn = None

    if two_views:

        from .base import _collate_two_views

        collate_fn = _collate_two_views



    bs = int(cfg["train"]["batch_size"])

    nw = int(dcfg.get("num_workers", 4))

    balanced = bool(dcfg.get("balanced_sampling", False))



    train_subset = Subset(dataset_train, train_idx)

    if balanced:

        weights = _train_sampler_weights(train_label_ids, train_idx)

        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

        train_loader = DataLoader(

            train_subset, batch_size=bs, sampler=sampler,

            num_workers=nw, pin_memory=True, drop_last=True, collate_fn=collate_fn,

        )

    else:

        train_loader = DataLoader(

            train_subset, batch_size=bs, shuffle=True,

            num_workers=nw, pin_memory=True, drop_last=True, collate_fn=collate_fn,

        )



    val_loader = DataLoader(

        Subset(eval_for_val, val_idx), batch_size=bs, shuffle=False,

        num_workers=nw, pin_memory=True,

    )

    test_loader = DataLoader(

        Subset(dataset_test, test_idx), batch_size=bs, shuffle=False,

        num_workers=nw, pin_memory=True,

    )



    train_counts = Counter(train_label_ids[i] for i in train_idx)

    samples_per_class = [train_counts.get(i, 0) for i in range(len(label2id))]

    return (train_loader, val_loader, test_loader), label2id, samples_per_class



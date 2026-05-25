from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class AugmentConfig:
    temporal_crop: bool = True
    temporal_jitter: bool = True
    gaussian_noise: float = 0.01
    joint_mask: float = 0.1
    spatial_scale_min: float = 0.9
    spatial_scale_max: float = 1.1
    rotation_deg: float = 15.0
    motion_blur: bool = True


class SkeletonAugmentor:
    """Skeleton sequence augmentations for contrastive views."""

    def __init__(self, cfg: AugmentConfig, training: bool = True):
        self.cfg = cfg
        self.training = training

    def __call__(self, x: np.ndarray, view_id: int = 0) -> np.ndarray:
        if not self.training:
            return x.copy()
        rng = np.random.default_rng(view_id + random.randint(0, 10_000))
        out = x.copy().astype(np.float32)
        if self.cfg.temporal_crop and out.shape[0] > 8:
            out = self._temporal_crop(out, rng)
        if self.cfg.temporal_jitter:
            out = self._temporal_jitter(out, rng)
        if self.cfg.gaussian_noise > 0:
            out = out + rng.normal(0, self.cfg.gaussian_noise, out.shape).astype(np.float32)
        if self.cfg.joint_mask > 0:
            out = self._joint_mask(out, rng)
        out = self._spatial_scale(out, rng)
        out = self._rotation(out, rng)
        if self.cfg.motion_blur:
            out = self._motion_blur(out, rng)
        return out.astype(np.float32)

    def _temporal_crop(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        t = x.shape[0]
        ratio = rng.uniform(0.7, 1.0)
        new_t = max(8, int(t * ratio))
        start = rng.integers(0, max(1, t - new_t + 1))
        crop = x[start : start + new_t]
        idx = np.linspace(0, new_t - 1, t).astype(int)
        return crop[idx]

    def _temporal_jitter(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        t = x.shape[0]
        shift = int(rng.integers(-2, 3))
        if shift == 0:
            return x
        return np.roll(x, shift, axis=0)

    def _joint_mask(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        j = x.shape[1]
        mask = rng.random(j) > self.cfg.joint_mask
        out = x.copy()
        out[:, ~mask, :] = 0.0
        return out

    def _spatial_scale(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        s = rng.uniform(self.cfg.spatial_scale_min, self.cfg.spatial_scale_max)
        center = x.mean(axis=(0, 1), keepdims=True)
        return (x - center) * s + center

    def _rotation(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        deg = rng.uniform(-self.cfg.rotation_deg, self.cfg.rotation_deg)
        rad = np.deg2rad(deg)
        c, s = np.cos(rad), np.sin(rad)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        out = x.copy()
        xy = out[..., :2].reshape(-1, 2)
        out[..., :2] = (xy @ rot.T).reshape(out.shape[:-1] + (2,))
        return out

    def _motion_blur(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        k = int(rng.integers(2, 5))
        if x.shape[0] < k:
            return x
        kernel = np.ones(k, dtype=np.float32) / k
        out = x.copy()
        for j in range(x.shape[1]):
            for c in range(x.shape[2]):
                out[:, j, c] = np.convolve(x[:, j, c], kernel, mode="same")
        return out

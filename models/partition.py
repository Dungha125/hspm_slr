from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass
class JointConfig:
    total: int = 67
    coord_dim: int = 3
    left_hand: Sequence[int] = (0, 21)
    right_hand: Sequence[int] = (21, 42)
    face: Sequence[int] = (42, 57)
    body: Sequence[int] = (57, 67)

    @classmethod
    def from_dict(cls, d: dict) -> "JointConfig":
        return cls(
            total=int(d["total"]),
            coord_dim=int(d.get("coord_dim", 3)),
            left_hand=tuple(d["left_hand"]),
            right_hand=tuple(d["right_hand"]),
            face=tuple(d["face"]),
            body=tuple(d["body"]),
        )


@dataclass
class SkeletonParts:
    left_hand: torch.Tensor
    right_hand: torch.Tensor
    face: torch.Tensor
    body: torch.Tensor
    mask: torch.Tensor


def _slice_part(x: torch.Tensor, span: Sequence[int]) -> torch.Tensor:
    s, e = int(span[0]), int(span[1])
    if e <= s:
        return x.new_zeros(x.shape[0], x.shape[1], 0, x.shape[3])
    return x[:, :, s:e, :]


def split_skeleton(x: torch.Tensor, joints: JointConfig) -> SkeletonParts:
    b = x.size(0)
    lh = _slice_part(x, joints.left_hand)
    rh = _slice_part(x, joints.right_hand)
    face = _slice_part(x, joints.face)
    body = _slice_part(x, joints.body)
    mask = torch.tensor(
        [
            float(lh.size(2) > 0),
            float(rh.size(2) > 0),
            float(face.size(2) > 0),
            float(body.size(2) > 0),
        ],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 4).expand(b, 4)
    return SkeletonParts(lh, rh, face, body, mask)


def normalize_part(part: torch.Tensor, kind: str) -> torch.Tensor:
    if part.numel() == 0:
        return part
    if kind in ("left_hand", "right_hand"):
        return part - part[:, :, 0:1, :]
    if kind == "body":
        return part - part.mean(dim=2, keepdim=True)
    return part

from __future__ import annotations

import torch


def temporal_diff(x: torch.Tensor) -> torch.Tensor:
    dx = x[:, 1:] - x[:, :-1]
    z = torch.zeros_like(x[:, :1])
    return torch.cat([z, dx], dim=1)


def encode_motion_pva(x: torch.Tensor) -> torch.Tensor:
    """
    Position, velocity, acceleration concatenated.

    v_t = x_t - x_{t-1}
    a_t = v_t - v_{t-1}
    """
    vel = temporal_diff(x)
    acc = temporal_diff(vel)
    return torch.cat([x, vel, acc], dim=-1)

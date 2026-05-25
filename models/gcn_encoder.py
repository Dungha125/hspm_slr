from __future__ import annotations

import torch
import torch.nn as nn


class GraphConv(nn.Module):
  def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
    super().__init__()
    self.linear = nn.Linear(in_dim, out_dim)
    self.act = nn.GELU()
    self.dropout = nn.Dropout(dropout)

  def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
    # x: [B, T, V, C], adj: [V, V]
    support = torch.einsum("vw,btvc->btwc", adj, x)
    return self.dropout(self.act(self.linear(support)))


class GCNEncoder(nn.Module):
  """Chain graph over joints per frame, then temporal mean."""

  def __init__(
    self,
    num_joints: int,
    in_channels: int,
    hidden_dim: int,
    out_dim: int,
    num_layers: int = 2,
    dropout: float = 0.1,
  ):
    super().__init__()
    self.num_joints = num_joints
    adj = torch.eye(num_joints)
    for i in range(num_joints - 1):
      adj[i, i + 1] = 1.0
      adj[i + 1, i] = 1.0
    deg = adj.sum(dim=1).clamp_min(1.0)
    adj = adj / deg.unsqueeze(1)
    self.register_buffer("adj", adj)
    dims = [in_channels] + [hidden_dim] * num_layers
    self.layers = nn.ModuleList([GraphConv(dims[i], dims[i + 1], dropout) for i in range(num_layers)])
    self.out_proj = nn.Linear(hidden_dim, out_dim)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = x
    for layer in self.layers:
      h = layer(h, self.adj)
    h = h.mean(dim=2)
    return self.out_proj(h)

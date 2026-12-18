#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import torch
import torch.nn as nn


class GlobalStateInitializer(nn.Module):
    """
    Initialize graph-level global state g from node and pair features.
    """

    def __init__(self, node_dim: int, pair_dim: int, global_dim: int):
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, global_dim),
            nn.GELU(),
            nn.Linear(global_dim, global_dim),
        )
        self.pair_proj = nn.Sequential(
            nn.Linear(pair_dim, global_dim),
            nn.GELU(),
            nn.Linear(global_dim, global_dim),
        )
        self.fuse = nn.Sequential(
            nn.Linear(global_dim * 2, global_dim),
            nn.GELU(),
            nn.Linear(global_dim, global_dim),
        )
        self.ln = nn.LayerNorm(global_dim)

    def forward(self, h: torch.Tensor, z: torch.Tensor):
        h_pool = h.mean(dim=0, keepdim=True)
        if z is None or z.numel() == 0:
            z_pool = torch.zeros((1, self.pair_proj[0].in_features), device=h.device, dtype=h.dtype)
        else:
            z_pool = z.mean(dim=0, keepdim=True)

        g = self.fuse(torch.cat([self.node_proj(h_pool), self.pair_proj(z_pool)], dim=-1))
        return self.ln(g)

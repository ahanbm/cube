"""Cost-to-go network, shaped like DeepCubeA's.

DeepCubeA (Agostinelli et al., 2019) used 5000 -> 1000 dense layers followed by
four 1000-wide residual blocks for the 3x3. Sizes are configurable here because a
2x2 needs a fraction of that, and the staged 4x4 nets will each see a smaller
projected input than the unstaged control.
"""

from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(width, width),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.BatchNorm1d(width),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.body(x))


class CostToGoNet(nn.Module):
    def __init__(self, input_dim: int, hidden1: int = 5000, hidden2: int = 1000, num_blocks: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(hidden2) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, input_dim) -> (B,) estimated moves to solved."""
        return self.head(self.blocks(self.stem(x))).squeeze(-1)

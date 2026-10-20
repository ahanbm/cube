"""Network input encodings.

Full-state one-hot only for now; per-stage projected encodings arrive with
projections.py. Six categories is too few for a learned embedding to help.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

NUM_COLOURS = 6


def one_hot(states: torch.Tensor) -> torch.Tensor:
    """(..., S) uint8 colours -> (..., S*6) float32."""
    return F.one_hot(states.long(), NUM_COLOURS).flatten(-2).float()


def input_dim(num_stickers: int) -> int:
    return num_stickers * NUM_COLOURS

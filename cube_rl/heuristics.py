"""Hand-made heuristics, and tools for judging any heuristic against exact distances.

These are what a learned net gets compared against:

- `zero_heuristic` (in search.py) knows nothing: BWAS becomes uniform-cost search.
- `misplaced_heuristic` is a cheap hand-written estimate that never overestimates.
- `exact_heuristic` is perfect, from the 2x2 BFS table: the best any net could do.
- `noisy_heuristic` adds fixed per-state Gaussian error to another heuristic, to
  imitate a trained net that is roughly right and sometimes wrong.

`compare_to_exact` measures how a heuristic's estimates differ from the truth,
broken down by true distance.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .encoding import NUM_COLOURS
from .engine import CubeEngine
from .bfs import ExactTable
from .search import Heuristic


def misplaced_divisor(engine: CubeEngine) -> int:
    """Most stickers any one move in the engine's move set carries to another face."""
    face = torch.arange(engine.num_stickers) // (engine.n * engine.n)
    perm = engine.perm.cpu()
    return int((face[perm] != face).sum(dim=1).max())


def misplaced_heuristic(engine: CubeEngine) -> Heuristic:
    """Stickers not matching their face's most common colour, over `misplaced_divisor`.

    Comparing against each face's most common colour, not a fixed one, keeps
    the estimate rotation-invariant like the goal test. A face's count can only
    drop by as many stickers as arrive on it, so one move lowers the total by at
    most the divisor, and the estimate never exceeds the true distance.
    """
    area = engine.n * engine.n
    divisor = float(misplaced_divisor(engine))

    def heuristic(states: torch.Tensor) -> torch.Tensor:
        faces = states.reshape(states.shape[0], 6, area).long()
        most_common = F.one_hot(faces, NUM_COLOURS).sum(dim=2).max(dim=2).values  # (B, 6)
        return (area - most_common).sum(dim=1).float() / divisor

    return heuristic


def exact_heuristic(table: ExactTable) -> Heuristic:
    """Exact 2x2 distances (`bfs.exact_table()`): a perfect heuristic."""

    def heuristic(states: torch.Tensor) -> torch.Tensor:
        distances = table.distance(states.cpu().numpy())
        return torch.as_tensor(distances, dtype=torch.float32, device=states.device)

    return heuristic


_MASK64 = (1 << 64) - 1


def _splitmix64(x: np.ndarray) -> np.ndarray:
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def noisy_heuristic(base: Heuristic, sigma: float, seed: int = 0) -> Heuristic:
    """`base` plus Gaussian noise with standard deviation `sigma`, clamped at zero.

    The noise is a fixed function of the state (hashed with `seed`), not drawn
    fresh per call: a trained net is deterministic, and a search that saw a
    different value each time it met a state would be testing something else.
    """
    rng = np.random.default_rng(seed)
    weights: dict[int, np.ndarray] = {}

    def uniforms(states: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        s = states.shape[1]
        if s not in weights:
            weights[s] = rng.integers(0, 2**63, size=(2, s), dtype=np.uint64) | np.uint64(1)
        x = states.cpu().numpy().astype(np.uint64) + np.uint64(1)
        with np.errstate(over="ignore"):
            h1 = _splitmix64((x * weights[s][0]).sum(axis=1, dtype=np.uint64))
            h2 = _splitmix64((x * weights[s][1]).sum(axis=1, dtype=np.uint64))
        scale = 1.0 / float(1 << 53)
        u1 = ((h1 >> np.uint64(11)).astype(np.float64) + 0.5) * scale
        u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) * scale
        return u1, u2

    def heuristic(states: torch.Tensor) -> torch.Tensor:
        h = base(states)
        if sigma == 0 or states.shape[0] == 0:
            return h
        u1, u2 = uniforms(states)
        z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)
        noise = torch.as_tensor(z * sigma, dtype=h.dtype, device=h.device)
        return (h + noise).clamp_min(0)

    return heuristic


def compare_to_exact(
    heuristic: Heuristic, states: torch.Tensor, distances: torch.Tensor
) -> dict:
    """How a heuristic's estimates differ from the exact distances of `states`.

    Returns overall stats plus, per true distance: count, mean estimate, mean
    error (estimate - truth) and the fraction of states it overestimates.
    """
    estimates = heuristic(states).float().cpu()
    truth = distances.float().cpu()
    error = estimates - truth
    report = {
        "count": len(truth),
        "mean_abs_error": round(error.abs().mean().item(), 3),
        "overestimate_fraction": round((error > 1e-6).float().mean().item(), 3),
        "correlation": round(torch.corrcoef(torch.stack([estimates, truth]))[0, 1].item(), 4)
        if len(truth) > 1 and truth.std() > 0 and estimates.std() > 0 else float("nan"),
        "by_distance": [],
    }
    for d in sorted(set(distances.tolist())):
        at = distances == d
        report["by_distance"].append({
            "distance": d,
            "count": int(at.sum()),
            "mean_estimate": round(estimates[at].mean().item(), 3),
            "mean_error": round(error[at].mean().item(), 3),
            "overestimate_fraction": round((error[at] > 1e-6).float().mean().item(), 3),
        })
    return report

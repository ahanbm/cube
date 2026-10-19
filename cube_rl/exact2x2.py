"""Exact distance to solved for every 2x2 state: the ground truth for the 2x2.

The 2x2 has 3,674,160 states up to whole-cube rotation, few enough to search
completely. The table is built by breadth-first search using only U, R and F
turns. Those never move the down-back-left (DBL) corner, so every state the
search meets is already in one fixed orientation, and since any D, L or B turn
equals a U, R or F turn followed by a rotation, the distances are the true
half-turn-metric distances under the full 18-move set.

With DBL fixed, a state is determined by its other 21 stickers. At 3 bits per
colour that packs into one int64, so the table is a sorted key array plus a
distance per key, and lookup is a vectorised binary search.

To look up a state in any orientation, `normalize` first applies whichever of
the 24 rotations puts the DBL corner home. The table is cached under
cube_rl/data/ after the first build, which takes well under a minute.
"""

from __future__ import annotations

import numpy as np
import torch

from .coords import cubie_centres, solved_state
from .engine import CubeEngine
from .moves import CACHE_DIR
from .pruning import rotation_perms

N = 2
FIXED_CORNER_TOKENS = ("U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2")

# Number of states at each distance 0-11, half-turn metric, up to rotation.
EXPECTED_COUNTS = (1, 9, 54, 321, 1847, 9992, 50136, 227536, 870072, 1887748, 623800, 2644)
NUM_STATES = sum(EXPECTED_COUNTS)  # 3,674,160

CACHE_PATH = CACHE_DIR / "exact_2x2.npz"
CACHE_FORMAT = 1

_SOLVED = torch.as_tensor(solved_state(N))
DBL = torch.as_tensor(np.flatnonzero((cubie_centres(N) == -1).all(axis=1)))
FREE = torch.as_tensor(np.setdiff1d(np.arange(_SOLVED.numel()), DBL.numpy()))
_SHIFTS = 3 * torch.arange(FREE.numel(), dtype=torch.long)


def pack(states: torch.Tensor) -> torch.Tensor:
    """(B, 24) uint8 with DBL home -> (B,) int64 key."""
    return (states[:, FREE].long() << _SHIFTS).sum(dim=1)


def unpack(keys: torch.Tensor) -> torch.Tensor:
    """(B,) int64 key -> (B, 24) uint8 state with DBL home."""
    states = _SOLVED.repeat(keys.shape[0], 1)
    states[:, FREE] = ((keys.unsqueeze(1) >> _SHIFTS) & 7).to(torch.uint8)
    return states


def _in_sorted(sorted_keys: np.ndarray, keys: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(sorted_keys, keys).clip(max=len(sorted_keys) - 1)
    return sorted_keys[pos] == keys


class Exact2x2:
    def __init__(self, keys: np.ndarray, distances: np.ndarray):
        self.keys = keys            # (3,674,160,) int64, sorted
        self.distances = distances  # (3,674,160,) uint8
        self._rotations = torch.tensor(rotation_perms(N), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.keys)

    @classmethod
    def build(cls, chunk: int = 250_000) -> "Exact2x2":
        engine = CubeEngine(N, tokens=FIXED_CORNER_TOKENS, device="cpu")
        frontier = engine.solved(1)
        visited = pack(frontier).numpy()
        levels_keys, levels_dist = [visited], [np.zeros(1, dtype=np.uint8)]

        depth = 0
        while frontier.shape[0]:
            depth += 1
            keys, states = [], []
            for start in range(0, frontier.shape[0], chunk):
                children = engine.expand(frontier[start:start + chunk]).reshape(-1, engine.num_stickers)
                k, first = np.unique(pack(children).numpy(), return_index=True)
                fresh = ~_in_sorted(visited, k)
                keys.append(k[fresh])
                states.append(children[torch.as_tensor(first[fresh])])
            # dedupe again across chunks
            k, first = np.unique(np.concatenate(keys), return_index=True)
            frontier = torch.cat(states)[torch.as_tensor(first)]
            visited = np.sort(np.concatenate([visited, k]))
            levels_keys.append(k)
            levels_dist.append(np.full(len(k), depth, dtype=np.uint8))

        keys = np.concatenate(levels_keys)
        distances = np.concatenate(levels_dist)
        order = np.argsort(keys)
        return cls(keys[order], distances[order])

    @classmethod
    def load(cls, use_cache: bool = True) -> "Exact2x2":
        if use_cache and CACHE_PATH.exists():
            with np.load(CACHE_PATH) as data:
                if int(data["format"]) == CACHE_FORMAT:
                    return cls(data["keys"], data["distances"])
        table = cls.build()
        if use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                CACHE_PATH, format=np.int64(CACHE_FORMAT),
                keys=table.keys, distances=table.distances,
            )
        return table

    def counts(self) -> list[int]:
        return np.bincount(self.distances).tolist()

    def normalize(self, states: torch.Tensor) -> torch.Tensor:
        """Rotate each state so the DBL corner is home: (B, 24) -> (B, 24)."""
        states = states.cpu()
        b, s = states.shape
        rotated = states.index_select(1, self._rotations.reshape(-1)).view(b, -1, s)
        home = (rotated[:, :, DBL] == _SOLVED[DBL]).all(dim=2)  # (B, 24)
        if not bool((home.sum(dim=1) == 1).all()):
            raise ValueError("not a legal 2x2 state: no unique rotation puts DBL home")
        return rotated[torch.arange(b), home.to(torch.int32).argmax(dim=1)]

    def distance(self, states: torch.Tensor) -> torch.Tensor:
        """Exact moves to solved for each state in any orientation: (B, 24) -> (B,) long."""
        if states.shape[0] == 0:
            return torch.zeros(0, dtype=torch.long)
        keys = pack(self.normalize(states)).numpy()
        pos = np.searchsorted(self.keys, keys).clip(max=len(self.keys) - 1)
        if not bool((self.keys[pos] == keys).all()):
            raise ValueError("not a legal 2x2 state: missing from the exact table")
        return torch.as_tensor(self.distances[pos].astype(np.int64))

    def sample(
        self, count: int, generator: torch.Generator | None = None, distance: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Uniform random states, optionally all at one exact distance: (states, distances)."""
        pool = np.arange(len(self.keys)) if distance is None else np.flatnonzero(self.distances == distance)
        picks = pool[torch.randint(len(pool), (count,), generator=generator).numpy()]
        keys = torch.as_tensor(self.keys[picks])
        return unpack(keys), torch.as_tensor(self.distances[picks].astype(np.int64))

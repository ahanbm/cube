"""Exact distance to solved for every 2x2 state, by breadth-first search.

With one corner held fixed, a 2x2 has 3,674,160 states (7! placements x 3^6
twists). Holding the down-left-back (DLB) corner fixed means searching with U,
R and F turns only.

The 18-move engine also turns D, L and B, which moves that corner. On a 2x2, D
is U plus a whole-cube rotation (likewise L and B), so every state the engine
can produce is a rotation of a fixed-corner state at the same distance from
solved-up-to-rotation. `canonicalize` applies that rotation, so the table
answers distance queries for any legal 2x2 state.

    python -m cube_rl.bfs              # build (or load) and print the histogram
    python -m cube_rl.bfs --metric qtm
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from math import factorial

import numpy as np

from .coords import FACE_FROM_NORMAL, FACE_IDS, cubie_centres, enumerate_stickers, solved_state
from .moves import CACHE_DIR, compose, move_permutation, move_table

N = 2
NUM_STICKERS = 6 * N * N
NUM_STATES = factorial(7) * 3 ** 6  # 3,674,160
CACHE_FORMAT = 1

# Half-turn metric (the 18-move training set's metric) and quarter-turn metric.
METRIC_TOKENS = {
    "htm": ("U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2"),
    "qtm": ("U", "U'", "R", "R'", "F", "F'"),
}

# Base-6 digits: 6^24 - 1 < 2^63, so any 24-sticker colouring fits in an int64.
_POW6 = 6 ** np.arange(NUM_STICKERS, dtype=np.int64)


def encode(states: np.ndarray) -> np.ndarray:
    """(..., 24) uint8 colours -> (...,) int64 key, unique per colouring."""
    return (np.asarray(states).astype(np.int64) * _POW6).sum(axis=-1)


def decode(keys: np.ndarray) -> np.ndarray:
    return ((np.asarray(keys)[..., None] // _POW6) % 6).astype(np.uint8)


@lru_cache(maxsize=None)
def rotations() -> np.ndarray:
    """The 24 whole-cube rotations as sticker permutations, (24, 24)."""
    every_layer = (-1, 1)
    generators = [move_permutation(N, "x", every_layer, 1), move_permutation(N, "y", every_layer, 1)]
    identity = np.arange(NUM_STICKERS, dtype=np.int32)
    group = {identity.tobytes(): identity}
    frontier = [identity]
    while frontier:
        found = []
        for perm in frontier:
            for generator in generators:
                product = compose(perm, generator)
                if product.tobytes() not in group:
                    group[product.tobytes()] = product
                    found.append(product)
        frontier = found
    perms = np.stack(list(group.values()))
    if len(perms) != 24:
        raise AssertionError(f"rotation group has {len(perms)} elements, expected 24")
    perms.flags.writeable = False
    return perms


@lru_cache(maxsize=None)
def _fixed_corner() -> tuple[np.ndarray, np.ndarray]:
    """Sticker indices of the DLB corner and the colour each shows when solved."""
    _, normals = enumerate_stickers(N)
    indices = np.flatnonzero((cubie_centres(N) == (-1, -1, -1)).all(axis=1))
    colours = np.array(
        [FACE_IDS[FACE_FROM_NORMAL[tuple(int(v) for v in normals[i])]] for i in indices],
        dtype=np.uint8,
    )
    return indices, colours


def canonicalize(states: np.ndarray) -> np.ndarray:
    """Rotate each state so the DLB corner piece sits home in its solved orientation."""
    states = np.asarray(states, dtype=np.uint8)
    single = states.ndim == 1
    states = np.atleast_2d(states)

    rotated = states[:, rotations()]                      # (B, 24 rotations, 24)
    indices, colours = _fixed_corner()
    matches = (rotated[:, :, indices] == colours).all(axis=-1)
    if np.any(matches.sum(axis=1) != 1):
        raise ValueError("not a legal 2x2 state: no unique rotation brings the DLB corner home")

    canonical = rotated[np.arange(len(states)), matches.argmax(axis=1)]
    return canonical[0] if single else canonical


def breadth_first_search(tokens) -> tuple[np.ndarray, np.ndarray]:
    """Exact distances from solved under `tokens`. Returns (sorted keys, distances)."""
    table = move_table(N)
    perms = np.stack([table[t] for t in tokens])

    frontier = solved_state(N)[None]
    seen = encode(frontier)
    level_keys, level_dists = [seen], [np.zeros(1, dtype=np.uint8)]

    depth = 0
    while True:
        successors = frontier[:, perms].reshape(-1, NUM_STICKERS)
        keys, first = np.unique(encode(successors), return_index=True)
        new = ~np.isin(keys, seen, assume_unique=True)
        if not new.any():
            break
        depth += 1
        frontier = successors[first[new]]
        level_keys.append(keys[new])
        level_dists.append(np.full(int(new.sum()), depth, dtype=np.uint8))
        seen = np.union1d(seen, keys[new])

    keys, dists = np.concatenate(level_keys), np.concatenate(level_dists)
    if len(keys) != NUM_STATES:
        raise AssertionError(f"BFS reached {len(keys):,} states, expected {NUM_STATES:,}")
    order = np.argsort(keys)
    return keys[order], dists[order]


@dataclass(frozen=True)
class ExactTable:
    metric: str
    keys: np.ndarray   # (3,674,160,) int64, sorted
    dists: np.ndarray  # (3,674,160,) uint8

    @property
    def max_distance(self) -> int:
        return int(self.dists.max())

    def histogram(self) -> list[int]:
        return np.bincount(self.dists).tolist()

    def distance(self, states: np.ndarray) -> np.ndarray:
        """Exact distance of each state, in any orientation. Raises on illegal states."""
        keys = np.atleast_1d(encode(canonicalize(states)))
        at = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        if not np.all(self.keys[at] == keys):
            raise ValueError("state not in the table: not a legal 2x2 state")
        return self.dists[at]

    def sample(self, per_distance: int, rng: np.random.Generator):
        """Up to `per_distance` states at each exact distance >= 1, chosen uniformly."""
        chosen = []
        for d in range(1, self.max_distance + 1):
            pool = np.flatnonzero(self.dists == d)
            chosen.append(rng.choice(pool, size=min(per_distance, len(pool)), replace=False))
        index = np.concatenate(chosen)
        return decode(self.keys[index]), self.dists[index]

    def sample_uniform(self, count: int, rng: np.random.Generator):
        """States drawn uniformly from all 3,674,160, solved included."""
        index = rng.choice(len(self.keys), size=count, replace=False)
        return decode(self.keys[index]), self.dists[index]


@lru_cache(maxsize=None)
def exact_table(metric: str = "htm", rebuild: bool = False) -> ExactTable:
    """Load the cached table, or build and cache it (~15-30 s). `rebuild` skips the load."""
    if metric not in METRIC_TOKENS:
        raise ValueError(f"metric must be one of {sorted(METRIC_TOKENS)}, got {metric!r}")

    path = CACHE_DIR / f"bfs_2x2_{metric}.npz"
    if not rebuild and path.exists():
        with np.load(path, allow_pickle=False) as data:
            if int(data["format"]) == CACHE_FORMAT:
                return ExactTable(metric, data["keys"], data["dists"])

    keys, dists = breadth_first_search(METRIC_TOKENS[metric])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, format=np.int64(CACHE_FORMAT), keys=keys, dists=dists)
    return ExactTable(metric, keys, dists)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the 2x2 exact-distance table.")
    parser.add_argument("--metric", choices=sorted(METRIC_TOKENS), default="htm")
    parser.add_argument("--rebuild", action="store_true", help="rebuild even if a cached table exists")
    args = parser.parse_args(argv)

    table = exact_table(args.metric, rebuild=args.rebuild)
    histogram = table.histogram()
    print(f"2x2, {args.metric.upper()}: {len(table.keys):,} states, max distance {table.max_distance}")
    for d, count in enumerate(histogram):
        print(f"  {d:>2}  {count:>9,}")
    mean = sum(d * c for d, c in enumerate(histogram)) / len(table.keys)
    print(f"  mean distance {mean:.3f}")


if __name__ == "__main__":
    main()

"""Move permutation tables, generated from geometry rather than hand-written.

A move is (axis, layers, turns). Its rotation is an exact integer matrix, applied
to both a sticker's position and its normal; the sticker's cubie centre decides
whether the move touches it at all. Semantics throughout are `new = old[perm]`,
i.e. `perm[destination] = source`.

`X2` and `X'` are generated directly at turns=2 and turns=3 rather than by
composing `X` with itself, which keeps composition available as an independent
check in the test suite instead of being true by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .coords import (
    AXIS_IDS,
    cubie_centres,
    enumerate_stickers,
    ladder,
    num_stickers,
    sticker_index,
)

CACHE_DIR = Path(__file__).resolve().parent / "data"
CACHE_FORMAT = 1

# -90 degrees about the +axis (right-hand rule), which is a clockwise turn of the
# face on the positive side of that axis. Matches the JS MOVE_DEFS angles, where
# U/R/F are -pi/2 and D/L/B are +pi/2 (constants.js:62).
_BASE_ROTATIONS = {
    "x": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.int64),
    "y": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.int64),
    "z": np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.int64),
}

# face -> (axis, side); side +1 means the face sits at the positive end of the axis
FACE_SPECS = {
    "U": ("y", +1),
    "D": ("y", -1),
    "L": ("x", -1),
    "R": ("x", +1),
    "F": ("z", +1),
    "B": ("z", -1),
}

SUFFIX_QUARTERS = {"": 1, "'": 3, "2": 2}


def rotation_matrix(axis: str, turns: int) -> np.ndarray:
    matrix = np.eye(3, dtype=np.int64)
    for _ in range(turns % 4):
        matrix = _BASE_ROTATIONS[axis] @ matrix
    return matrix


def layers_for(n: int, face: str, width: int) -> tuple[int, ...]:
    """The `width` outermost ladder values on `face`'s side of its axis."""
    if not 1 <= width <= n:
        raise ValueError(f"width {width} out of range for N={n}")
    rungs = ladder(n)
    _, side = FACE_SPECS[face]
    chosen = rungs[n - width:] if side > 0 else rungs[:width]
    return tuple(int(v) for v in chosen)


def move_permutation(n: int, axis: str, layers, turns: int) -> np.ndarray:
    """Permutation for rotating `layers` about `axis` by `turns` base quarter-turns."""
    positions, normals = enumerate_stickers(n)
    centres = cubie_centres(n)
    rotation = rotation_matrix(axis, turns)

    perm = np.arange(num_stickers(n), dtype=np.int32)
    moved = np.isin(centres[:, AXIS_IDS[axis]], np.asarray(layers, dtype=np.int64))

    for source in np.flatnonzero(moved):
        destination = sticker_index(
            rotation @ positions[source], rotation @ normals[source], n
        )
        perm[destination] = source

    return perm


def face_move_permutation(n: int, face: str, quarters: int, width: int) -> np.ndarray:
    axis, side = FACE_SPECS[face]
    turns = quarters if side > 0 else -quarters
    return move_permutation(n, axis, layers_for(n, face, width), turns)


def standard_tokens(n: int) -> list[str]:
    """18 outer tokens, plus 18 wide tokens once there is an inner layer to carry."""
    tokens = [
        f"{face}{suffix}" for face in FACE_SPECS for suffix in SUFFIX_QUARTERS
    ]
    if n >= 4:
        tokens += [
            f"{face}w{suffix}" for face in FACE_SPECS for suffix in SUFFIX_QUARTERS
        ]
    return tokens


def _split_token(token: str) -> tuple[str, int, str]:
    face = token[0]
    rest = token[1:]
    width = 1
    if rest.startswith("w"):
        width = 2
        rest = rest[1:]
    return face, width, rest


@dataclass(frozen=True)
class MoveTable:
    n: int
    tokens: tuple[str, ...]
    perm: np.ndarray  # (M, 6N^2) int32

    def index(self, token: str) -> int:
        return self.tokens.index(token)

    def __getitem__(self, token: str) -> np.ndarray:
        return self.perm[self.index(token)]

    def subset(self, tokens) -> np.ndarray:
        return np.array([self.index(t) for t in tokens], dtype=np.int64)


def _build(n: int) -> MoveTable:
    tokens = standard_tokens(n)
    perm = np.empty((len(tokens), num_stickers(n)), dtype=np.int32)
    for i, token in enumerate(tokens):
        face, width, suffix = _split_token(token)
        perm[i] = face_move_permutation(n, face, SUFFIX_QUARTERS[suffix], width)
    return MoveTable(n=n, tokens=tuple(tokens), perm=perm)


@lru_cache(maxsize=None)
def move_table(n: int, use_cache: bool = True) -> MoveTable:
    path = CACHE_DIR / f"moves_n{n}.npz"
    if use_cache and path.exists():
        with np.load(path, allow_pickle=False) as data:
            if int(data["format"]) == CACHE_FORMAT:
                table = MoveTable(
                    n=n,
                    tokens=tuple(str(t) for t in data["tokens"]),
                    perm=data["perm"],
                )
                table.perm.flags.writeable = False
                return table

    table = _build(n)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            format=np.int64(CACHE_FORMAT),
            tokens=np.array(table.tokens),
            perm=table.perm,
        )
    table.perm.flags.writeable = False
    return table


def apply(state: np.ndarray, perm: np.ndarray) -> np.ndarray:
    return state[perm]


def compose(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Permutation for applying `first` then `second`."""
    return first[second]


def apply_sequence(state: np.ndarray, tokens, table: MoveTable) -> np.ndarray:
    for token in tokens:
        state = state[table[token]]
    return state

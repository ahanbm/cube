"""Sticker coordinates for an N x N x N cube.

Geometry uses an odd-integer ladder, L = [-(N-1), -(N-3), ..., N-1], so even and
odd N share one code path and every rotation stays an exact integer matrix op:

    N=2 -> [-1, 1]      N=3 -> [-2, 0, 2]      N=4 -> [-3, -1, 1, 3]

N=3 is the JS engine's [-1, 0, 1] scaled by 2. Cubie centres sit on the ladder;
a sticker sits one unit further out along its face normal, so the face plane is
at +-N and `centre = position - normal` recovers the cubie a sticker belongs to.

State is uint8[6*N^2] holding *colour ids* 0-5, not piece ids. Colours make 4x4
center pieces indistinguishable for free, which is what the centers stage needs.

Index is face-major, `f*N^2 + r*N + c`, with face order U, D, L, R, F, B and the
same per-face reading order as the JS `CubeState.getFacelets()` (cubeState.js:161).
An N=3 state is therefore byte-identical to the visualizer's facelet output.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

FACE_ORDER = ("U", "D", "L", "R", "F", "B")
FACE_IDS = {face: i for i, face in enumerate(FACE_ORDER)}

FACE_NORMALS = {
    "U": (0, 1, 0),
    "D": (0, -1, 0),
    "L": (-1, 0, 0),
    "R": (1, 0, 0),
    "F": (0, 0, 1),
    "B": (0, 0, -1),
}
FACE_FROM_NORMAL = {normal: face for face, normal in FACE_NORMALS.items()}

AXIS_IDS = {"x": 0, "y": 1, "z": 2}

# Per face: (row axis, row direction, col axis, col direction), direction +1 meaning
# the ladder read ascending. Transcribed from the getFacelets() docblock.
FACE_AXES = {
    "U": ("z", +1, "x", +1),
    "D": ("z", -1, "x", +1),
    "L": ("y", -1, "z", +1),
    "R": ("y", -1, "z", -1),
    "F": ("y", -1, "x", +1),
    "B": ("y", -1, "x", -1),
}


def ladder(n: int) -> np.ndarray:
    if n < 2:
        raise ValueError(f"cube size must be at least 2, got {n}")
    return np.arange(-(n - 1), n, 2, dtype=np.int64)


def num_stickers(n: int) -> int:
    return 6 * n * n


def _rc(coord: int, direction: int, n: int) -> int:
    ascending = (int(coord) + n - 1) // 2
    return ascending if direction > 0 else n - 1 - ascending


def sticker_index(position, normal, n: int) -> int:
    """Flat index of the sticker at `position` whose outward normal is `normal`."""
    face = FACE_FROM_NORMAL[tuple(int(v) for v in normal)]
    row_axis, row_dir, col_axis, col_dir = FACE_AXES[face]
    r = _rc(position[AXIS_IDS[row_axis]], row_dir, n)
    c = _rc(position[AXIS_IDS[col_axis]], col_dir, n)
    return FACE_IDS[face] * n * n + r * n + c


@lru_cache(maxsize=None)
def enumerate_stickers(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (positions, normals), each (6N^2, 3), ordered by flat sticker index."""
    rungs = ladder(n)
    size = num_stickers(n)
    positions = np.zeros((size, 3), dtype=np.int64)
    normals = np.zeros((size, 3), dtype=np.int64)
    seen = np.zeros(size, dtype=bool)

    for face in FACE_ORDER:
        normal = np.array(FACE_NORMALS[face], dtype=np.int64)
        normal_axis = int(np.flatnonzero(normal)[0])
        free_axes = [a for a in range(3) if a != normal_axis]
        for u in rungs:
            for v in rungs:
                position = np.zeros(3, dtype=np.int64)
                position[normal_axis] = normal[normal_axis] * n
                position[free_axes[0]] = u
                position[free_axes[1]] = v
                i = sticker_index(position, normal, n)
                if seen[i]:
                    raise AssertionError(f"sticker index {i} collided at N={n}")
                seen[i] = True
                positions[i] = position
                normals[i] = normal

    if not seen.all():
        raise AssertionError(f"sticker enumeration is not onto at N={n}")

    positions.flags.writeable = False
    normals.flags.writeable = False
    return positions, normals


@lru_cache(maxsize=None)
def cubie_centres(n: int) -> np.ndarray:
    """Cubie centre each sticker belongs to, (6N^2, 3), ordered by sticker index."""
    positions, normals = enumerate_stickers(n)
    centres = positions - normals
    centres.flags.writeable = False
    return centres


def solved_state(n: int) -> np.ndarray:
    return np.repeat(np.arange(6, dtype=np.uint8), n * n)


def facelet_string(state: np.ndarray, n: int) -> str:
    """Human-readable face letters, e.g. 'UUUUUUUUUDDD...' — for test failure output."""
    return "".join(FACE_ORDER[c] for c in state.tolist())

"""4x4 reduction stages: goal checks, stage views, reduction to a 3x3, and parity.

The reduction method solves a 4x4 in three stages:

  1. centers  each face's four center stickers are one colour, and the six face
              colours sit in a real cube's layout (a mirror-image layout cannot be
              finished as a 3x3)
  2. edges    additionally, the two wings of every edge show the same colours
              ("paired"), so each pair behaves like one 3x3 edge
  3. finish   a reduced 4x4 maps directly onto a 3x3 (`to_3x3`) and is solved
              with outer turns only

A reduced 4x4 can still be unsolvable as a 3x3. "OLL parity" is a single flipped
edge; "PLL parity" is an odd permutation of edges relative to corners. Neither
can happen on a real 3x3, and neither can be fixed with outer turns, so
`parity()` detects them and `fix_parity()` applies a known 4x4 sequence.

Goal checks accept NumPy arrays or torch tensors of shape (..., 96), so they can
serve as DAVI goal tests. Parity works on NumPy arrays only.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .coords import cubie_centres, enumerate_stickers, ladder, solved_state
from .moves import compose, move_permutation, move_table
from .notation import parse_sequence

N = 4

# Our notation has no inner-slice moves, so slice turns are written as a wide
# turn plus the opposite outer turn: r = Rw R', l = Lw L', r2 = Rw2 R2.
#   OLL parity, the wide-turn form of "r2 B2 U2 l U2 r' U2 r U2 F2 r F2 l' B2 r2"
#     (15 moves; the inner-slice form is 22 in our metric): flips the UF edge and
#     also moves the UL and UR edges and the two top front corners, which the 3x3
#     stage solves anyway.
#   PLL parity, "r2 U2 r2 Uw2 r2 Uw2": swaps two opposite top-layer edges and
#     also half-turns the top layer; the 3x3 stage undoes the half-turn.
# Both keep the cube reduced and toggle only their own parity (tests/test_stages.py).
OLL_PARITY_ALG = "Rw2 B2 U2 Lw U2 Rw' U2 Rw U2 F2 Rw F2 Lw' B2 Rw2"
PLL_PARITY_ALG = "Rw2 R2 U2 Rw2 R2 Uw2 Rw2 R2 Uw2"


# --- sticker classes ---------------------------------------------------------

def _outer_count(n: int) -> np.ndarray:
    """How many of each sticker's cubie coordinates sit on the outer layer."""
    return (np.abs(cubie_centres(n)) == n - 1).sum(axis=1)


@lru_cache(maxsize=None)
def center_indices() -> np.ndarray:
    """The 24 center stickers, face-major (reshape to (6, 4) for per-face groups)."""
    return np.flatnonzero(_outer_count(N) == 1)


@lru_cache(maxsize=None)
def wing_indices() -> np.ndarray:
    return np.flatnonzero(_outer_count(N) == 2)


@lru_cache(maxsize=None)
def corner_indices() -> np.ndarray:
    return np.flatnonzero(_outer_count(N) == 3)


@lru_cache(maxsize=None)
def wing_partners() -> np.ndarray:
    """For each wing sticker, the sticker on the same face of the other wing in its edge.

    The two wings of an edge sit at the same position except for the coordinate
    that is +-1 (the inner layer), which has opposite signs.
    """
    _, normals = enumerate_stickers(N)
    centres = cubie_centres(N)
    lookup = {(tuple(centres[i]), tuple(normals[i])): i for i in wing_indices()}
    partners = []
    for i in wing_indices():
        mirrored = np.where(np.abs(centres[i]) == 1, -centres[i], centres[i])
        partners.append(lookup[(tuple(mirrored), tuple(normals[i]))])
    return np.array(partners)


@lru_cache(maxsize=None)
def edge_wing_groups() -> np.ndarray:
    """The 48 wing stickers grouped by edge, (12, 4): both wings of each edge.

    Zeroing the inner-layer (+-1) coordinate of a wing's position gives the
    position of the 3x3 edge it belongs to.
    """
    centres = cubie_centres(N)
    groups: dict[tuple, list[int]] = {}
    for i in wing_indices():
        edge = tuple(np.where(np.abs(centres[i]) == 1, 0, centres[i]))
        groups.setdefault(edge, []).append(int(i))
    table = np.array(sorted(groups.values()))
    assert table.shape == (12, 4), table.shape
    return table


# --- valid colour layouts ----------------------------------------------------

@lru_cache(maxsize=None)
def whole_cube_rotations(n: int) -> np.ndarray:
    """The 24 whole-cube rotations as sticker permutations, (24, 6n^2)."""
    every_layer = tuple(int(v) for v in ladder(n))
    generators = [move_permutation(n, axis, every_layer, 1) for axis in ("x", "y")]
    identity = np.arange(6 * n * n, dtype=np.int32)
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
    assert len(perms) == 24, len(perms)
    return perms


@lru_cache(maxsize=None)
def valid_layouts() -> np.ndarray:
    """The 24 face-colour layouts of a real cube in any orientation, (24, 6)."""
    centres_3x3 = np.arange(6) * 9 + 4
    return solved_state(3)[whole_cube_rotations(3)][:, centres_3x3]


# --- goal checks (NumPy or torch) --------------------------------------------

_DEVICE_CACHE: dict[tuple[str, object], object] = {}


def _like(array: np.ndarray, reference, cache_key: str | None = None):
    """`array` as the same kind of object (and device) as `reference`."""
    if isinstance(reference, np.ndarray):
        return array
    if cache_key is not None:
        key = (cache_key, reference.device)
        cached = _DEVICE_CACHE.get(key)
        if cached is not None:
            return cached
    import torch
    tensor = torch.as_tensor(array, device=reference.device)
    if cache_key is not None:
        _DEVICE_CACHE[(cache_key, reference.device)] = tensor
    return tensor


def centers_solved(states):
    """Each face's centers are one colour, in a real cube's colour layout."""
    faces = states[..., _like(center_indices(), states, "center_indices")].reshape(*states.shape[:-1], 6, 4)
    uniform = (faces == faces[..., :1]).all(-1).all(-1)
    layout = faces[..., 0]
    layouts = _like(valid_layouts(), states, "valid_layouts")
    real = (layout[..., None, :] == layouts).all(-1).any(-1)
    return uniform & real


def edges_paired(states):
    """Both wings of every edge show the same colour on each face."""
    wings = states[..., _like(wing_indices(), states, "wing_indices")]
    partners = states[..., _like(wing_partners(), states, "wing_partners")]
    return (wings == partners).all(-1)


def paired_edge_count(states):
    """How many of the 12 edges have both wings paired, (...,)."""
    groups = _like(edge_wing_groups(), states, "edge_wing_groups")
    partners = _like(_partner_of_sticker(), states, "partner_of_sticker")
    stickers = states[..., groups]                     # (..., 12, 4)
    matched = stickers == states[..., partners[groups]]
    return matched.all(-1).sum(-1)


@lru_cache(maxsize=None)
def _partner_of_sticker() -> np.ndarray:
    """wing_partners() as a full 96-entry lookup: sticker -> its partner sticker."""
    lookup = np.arange(6 * N * N)
    lookup[wing_indices()] = wing_partners()
    return lookup


@lru_cache(maxsize=None)
def edges_at_least(k: int):
    """Goal test: centers solved and at least `k` of the 12 edges paired (any k).
    edges_at_least(12) accepts exactly the states is_reduced accepts."""
    if not 0 <= k <= 12:
        raise ValueError(f"k must be between 0 and 12, got {k}")

    def goal(states):
        return centers_solved(states) & (paired_edge_count(states) >= k)

    goal.__name__ = f"edges_at_least_{k}"
    return goal


def is_reduced(states):
    """Stages 1 and 2 done: the 4x4 can now be finished as a 3x3."""
    return centers_solved(states) & edges_paired(states)


# --- stage views -------------------------------------------------------------

@lru_cache(maxsize=None)
def _edge_view_indices() -> np.ndarray:
    return np.sort(np.concatenate([center_indices(), wing_indices()]))


def center_view(states):
    """Stage 1 input: the 24 center stickers."""
    return states[..., _like(center_indices(), states, "center_indices")]


def edge_view(states):
    """Stage 2 input: the 24 center stickers and the 48 wing stickers."""
    return states[..., _like(_edge_view_indices(), states, "edge_view_indices")]


@lru_cache(maxsize=None)
def _to_3x3_index() -> np.ndarray:
    # 3x3 rows/cols 0, 1, 2 read 4x4 rows/cols 0, 1, 3: corners stay corners,
    # one wing of each edge stands in for the edge, one center for the center.
    rc = [0, 1, 3]
    return np.array([f * 16 + rc[r] * 4 + rc[c] for f in range(6) for r in range(3) for c in range(3)])


def to_3x3(states):
    """A reduced 4x4 as the equivalent 3x3, (..., 54) in the 3x3 layout."""
    return states[..., _like(_to_3x3_index(), states, "to_3x3_index")]


# --- parity on reduced 4x4s (NumPy) ------------------------------------------

@lru_cache(maxsize=None)
def _pieces_3x3():
    """Edge and corner positions of a 3x3, with the lookups parity needs."""
    _, normals = enumerate_stickers(3)
    centres = cubie_centres(3)
    solved = solved_state(3)
    outer = (np.abs(centres) == 2).sum(axis=1)

    def positions(kind):
        found = {}
        for i in np.flatnonzero(outer == kind):
            found.setdefault(tuple(centres[i]), []).append(i)
        return list(found.values())

    # Edge orientation reference: the U/D sticker if the position has one, else
    # the F/B sticker. Under this standard choice only F and B quarter turns flip
    # edges, four at a time, so the total flip count mod 2 is invariant.
    def reference_first(stickers):
        def rank(i):
            axis = int(np.flatnonzero(normals[i])[0])
            return {1: 0, 2: 1, 0: 2}[axis]          # y (U/D), then z (F/B), then x
        return sorted(stickers, key=rank)

    edges = np.array([reference_first(s) for s in positions(2)])        # (12, 2)
    corners = np.array(positions(3))                                     # (8, 3)

    edge_id = np.full((6, 6), -1)
    for p, (ref, other) in enumerate(edges):
        edge_id[solved[ref], solved[other]] = edge_id[solved[other], solved[ref]] = p
    edge_ref_colour = solved[edges[:, 0]]

    corner_id = np.full(6 ** 3, -1)
    for p, stickers in enumerate(corners):
        a, b, c = sorted(solved[stickers])
        corner_id[(a * 6 + b) * 6 + c] = p

    return edges, corners, edge_id, edge_ref_colour, corner_id


def _canonical_3x3(states3: np.ndarray) -> np.ndarray:
    """Rotate each 3x3 so its centers read U..B = 0..5."""
    rotated = states3[:, whole_cube_rotations(3)]
    match = (rotated[:, :, np.arange(6) * 9 + 4] == np.arange(6)).all(-1)
    if np.any(match.sum(axis=1) != 1):
        raise ValueError("centers are not in a real cube's colour layout")
    return rotated[np.arange(len(states3)), match.argmax(axis=1)]


def _permutation_parity(perm: np.ndarray) -> np.ndarray:
    """(B, k) permutations -> (B,) parity, via the inversion count."""
    inversions = (perm[:, :, None] > perm[:, None, :]) & np.triu(np.ones(perm.shape[1:] * 2, bool), 1)
    return inversions.sum(axis=(1, 2)) % 2


def parity(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(oll, pll) flags for reduced 4x4 states. Raises if a state is not reduced."""
    states = np.atleast_2d(np.asarray(states, dtype=np.uint8))
    if not np.all(is_reduced(states)):
        raise ValueError("parity is only defined for reduced 4x4 states")

    cube = _canonical_3x3(to_3x3(states))
    edges, corners, edge_id, edge_ref_colour, corner_id = _pieces_3x3()

    ref, other = cube[:, edges[:, 0]], cube[:, edges[:, 1]]
    edge_perm = edge_id[ref, other]
    flipped = ref != edge_ref_colour[edge_perm]

    c = np.sort(cube[:, corners], axis=-1)
    corner_perm = corner_id[(c[..., 0].astype(int) * 6 + c[..., 1]) * 6 + c[..., 2]]

    for perm, size in ((edge_perm, 12), (corner_perm, 8)):
        if np.any(np.sort(perm, axis=1) != np.arange(size)):
            raise ValueError("pieces do not form a legal cube")

    oll = flipped.sum(axis=1) % 2 == 1
    pll = _permutation_parity(edge_perm) != _permutation_parity(corner_perm)
    return oll, pll


# --- stage 2 start states ----------------------------------------------------

# Standard edge-pairing sequences. Each leaves every center sticker of a solved
# cube in place, so as a permutation it maps each face's centers onto that same
# face, which preserves "centers solved" from any state. Outer turns do too.
CENTER_PRESERVING_MACROS = (
    "Uw' R U R' F R' F' R Uw",
    "Dw R F' U R' F Dw'",
    "Uw R U' R' Uw'",
    "Uw L' U L Uw'",
    "Dw' L' U L Dw",
    "Uw R U R' Uw'",
)


def stage2_starts(count: int, length: int, rng: np.random.Generator) -> np.ndarray:
    """Scrambled 4x4s with solved centers: where stage 2 begins, (count, 96).

    Each step applies a random outer turn or center-preserving macro. Not uniform
    over all such states, but it scrambles wings, corners and edge pairings.
    """
    table = move_table(N)
    perms = np.stack(
        [table[t] for t in table.tokens if "w" not in t]
        + [_alg_perm(m) for m in CENTER_PRESERVING_MACROS]
    )
    states = np.tile(solved_state(N), (count, 1))
    for choice in rng.integers(len(perms), size=(length, count)):
        states = np.take_along_axis(states, perms[choice], axis=1)
    return states


@lru_cache(maxsize=None)
def _alg_perm(alg: str) -> np.ndarray:
    table = move_table(N)
    perm = np.arange(6 * N * N, dtype=np.int32)
    for token in parse_sequence(alg):
        perm = compose(perm, table[token])
    return perm


def fix_parity(state: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Make a reduced 4x4 solvable as a 3x3. Returns (fixed state, moves applied)."""
    state = np.asarray(state, dtype=np.uint8)
    applied: list[str] = []
    oll, _ = parity(state)
    if oll[0]:
        state = state[_alg_perm(OLL_PARITY_ALG)]
        applied += parse_sequence(OLL_PARITY_ALG)
    _, pll = parity(state)
    if pll[0]:
        state = state[_alg_perm(PLL_PARITY_ALG)]
        applied += parse_sequence(PLL_PARITY_ALG)
    return state, applied

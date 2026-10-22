"""Convert 4x4 states and moves between CayleyPy and our engine.

CayleyPy (Chervov et al. 2025, github.com/khoruzhii/cayleypy-cube at f02604f)
stores a 4x4 as 96 colour ids in the Kaggle Santa 2023 layout, faces U, F, R, B,
L, D, and turns it with 24 single-layer quarter turns: f0-f3, r0-r3, d0-d3 and
their inverses. Layer i is counted in from the F, R or D face, and f0, r0 and d0
turn those faces clockwise, so they are our F, R and D. Its metric, where an
inner slice turn counts once and a half turn twice, is what the paper calls UQTM.
Like ours, a move is applied as `new = old[perm]` (torch.gather in its searcher).

The sticker mapping is derived, not hand-written: it is the one mapping under
which every CayleyPy move acts as the matching layer turn of ours and CayleyPy's
solved state becomes ours. `mapping()` checks that exactly one exists.

Our move set (18 outer and 18 wide turns, a half turn counting once) has no
inner slices, so solutions convert through layer turns, (axis, layer, quarter
turns) in our axis convention, and their length can be counted in either metric.

The data files in cayley_data/ are CayleyPy's (MIT licence): the move table,
solved state, and its 43 Santa and 100 random 4x4 test states.
"""

from __future__ import annotations

import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .coords import ladder, solved_state
from .moves import FACE_SPECS, SUFFIX_QUARTERS, layers_for, move_permutation
from .notation import parse_token

N = 4
DATA_DIR = Path(__file__).resolve().parent / "cayley_data"
LAYERS = tuple(int(v) for v in ladder(N))  # -3, -1, 1, 3

LayerTurn = tuple[str, int, int]  # (axis, layer, quarter turns 1-3 about the +axis)

# family -> (axis, layers counted in from its face, clockwise quarter turns)
_FAMILIES = {"f": ("z", LAYERS[::-1], 1), "r": ("x", LAYERS[::-1], 1), "d": ("y", LAYERS, 3)}
_FAMILY_OF_AXIS = {axis: family for family, (axis, _, _) in _FAMILIES.items()}


# --- moves ------------------------------------------------------------------------


def cayley_turn(name: str) -> LayerTurn:
    """CayleyPy move name, e.g. "r1'", -> layer turn."""
    axis, layers, clockwise = _FAMILIES[name[0]]
    return axis, layers[int(name[1])], 4 - clockwise if name.endswith("'") else clockwise


def layer_permutation(turn: LayerTurn) -> np.ndarray:
    """Our sticker permutation for one layer turn, inner slices included."""
    axis, layer, quarters = turn
    return move_permutation(N, axis, (layer,), quarters)


def our_turns(tokens) -> list[LayerTurn]:
    """Our move tokens, e.g. ["Rw", "U2"], -> layer turns (a wide turn is two)."""
    turns = []
    for token in tokens:
        token = parse_token(token)
        face, width = token[0], 2 if "w" in token else 1
        axis, side = FACE_SPECS[face]
        quarters = SUFFIX_QUARTERS[token[width:]]
        turns += [(axis, layer, quarters * side % 4) for layer in layers_for(N, face, width)]
    return turns


def _runs(turns) -> list[tuple[str, np.ndarray]]:
    """Merge consecutive same-axis turns, which commute, into net quarter turns per
    layer, dropping runs that cancel out (so R U U' R' leaves nothing)."""
    runs = []
    for axis, layer, quarters in turns:
        if not runs or runs[-1][0] != axis:
            runs.append((axis, np.zeros(len(LAYERS), dtype=np.int64)))
        net = runs[-1][1]
        net[LAYERS.index(layer)] = (net[LAYERS.index(layer)] + quarters) % 4
        if not net.any():
            runs.pop()
    return runs


def to_cayley_names(turns) -> list[str]:
    """Shortest CayleyPy move list for these layer turns; its length is the UQTM length."""
    names = []
    for axis, net in _runs(turns):
        family = _FAMILY_OF_AXIS[axis]
        _, layers, clockwise = _FAMILIES[family]
        for layer, quarters in zip(LAYERS, net.tolist()):
            name = f"{family}{layers.index(layer)}"
            names += {0: [], clockwise: [name], 2: [name, name]}.get(quarters, [name + "'"])
    return names


@lru_cache(maxsize=None)
def _shortest_on_axis(axis: str) -> dict[tuple[int, ...], tuple[str, ...]]:
    """Every net per-layer turn on one axis -> shortest list of our tokens for it."""
    faces = [face for face, (a, _) in FACE_SPECS.items() if a == axis]
    tokens = [f + w + s for f in faces for w in ("", "w") for s in SUFFIX_QUARTERS]
    effect = {t: _runs(our_turns([t]))[0][1] for t in tokens}
    best = {(0,) * len(LAYERS): ()}
    frontier = [np.zeros(len(LAYERS), dtype=np.int64)]
    while frontier:
        nxt = []
        for net in frontier:
            for token in tokens:
                reached = (net + effect[token]) % 4
                if tuple(reached) not in best:
                    best[tuple(reached)] = best[tuple(net)] + (token,)
                    nxt.append(reached)
        frontier = nxt
    return best


def to_our_tokens(turns) -> list[str]:
    """Shortest list of our tokens for these layer turns, e.g. an inner slice is two."""
    return [t for axis, net in _runs(turns) for t in _shortest_on_axis(axis)[tuple(net.tolist())]]


def uqtm_length(turns) -> int:
    return len(to_cayley_names(turns))


def our_length(turns) -> int:
    return len(to_our_tokens(turns))


# --- states -----------------------------------------------------------------------


@lru_cache(maxsize=None)
def cayley_moves() -> tuple[tuple[str, ...], np.ndarray]:
    """CayleyPy's move names and permutations, (24,) and (24, 96)."""
    data = json.loads((DATA_DIR / "p002.json").read_text())
    return tuple(data["names"]), np.array(data["actions"], dtype=np.int64)


def load_states(name: str) -> np.ndarray:
    """A CayleyPy state file from cayley_data/, e.g. "p002-t000-santa", as (B, 96)."""
    import torch

    return torch.load(DATA_DIR / f"{name}.pt", weights_only=True).numpy().astype(np.int64)


@lru_cache(maxsize=None)
def mapping() -> tuple[np.ndarray, np.ndarray]:
    """(sigma, colours): our sticker k shows CayleyPy sticker sigma[k], and
    CayleyPy colour c is our colour colours[c].

    Every move must commute with the mapping: theirs[sigma] == sigma[ours]. Fixing
    one sticker's image fixes its whole orbit by following the moves, so each orbit
    has only a few candidates; the solved states' colours pick among them.
    """
    names, theirs = cayley_moves()
    ours = [layer_permutation(cayley_turn(name)) for name in names]
    target = load_states("p002-t000").reshape(-1)
    solved = solved_state(N).astype(np.int64)

    def follow(seed: int, image: int) -> dict[int, int] | None:
        sigma, stack = {seed: image}, [seed]
        while stack:
            k = stack.pop()
            for p_ours, p_theirs in zip(ours, theirs):
                k2, j2 = int(p_ours[k]), int(p_theirs[sigma[k]])
                if k2 not in sigma:
                    sigma[k2] = j2
                    stack.append(k2)
                elif sigma[k2] != j2:
                    return None
        return sigma if len(set(sigma.values())) == len(sigma) else None

    orbits, unplaced = [], set(range(len(solved)))
    while unplaced:
        seed = min(unplaced)
        candidates = [s for j in range(len(solved)) if (s := follow(seed, j))]
        orbits.append(candidates)
        unplaced -= set(candidates[0])

    found = []
    for parts in itertools.product(*orbits):
        sigma = np.empty(len(solved), dtype=np.int64)
        for part in parts:
            sigma[list(part)] = list(part.values())
        pairs = set(zip(target[sigma].tolist(), solved.tolist()))
        if len(set(sigma)) == len(sigma) and len(pairs) == len({a for a, _ in pairs}) == 6:
            colours = np.zeros(6, dtype=np.int64)
            for theirs_colour, ours_colour in pairs:
                colours[theirs_colour] = ours_colour
            found.append((sigma, colours))
    if len(found) != 1:
        raise AssertionError(f"expected exactly one sticker mapping, found {len(found)}")
    return found[0]


def to_ours(states: np.ndarray) -> np.ndarray:
    """CayleyPy states (..., 96) -> our states (..., 96) as uint8 colour ids."""
    sigma, colours = mapping()
    return colours[np.asarray(states, dtype=np.int64)[..., sigma]].astype(np.uint8)


def to_theirs(states: np.ndarray) -> np.ndarray:
    """Our states (..., 96) -> CayleyPy states (..., 96) as int8 colour ids."""
    sigma, colours = mapping()
    inverse = np.argsort(sigma)
    return np.argsort(colours)[np.asarray(states, dtype=np.int64)[..., inverse]].astype(np.int8)

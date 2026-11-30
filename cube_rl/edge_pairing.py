"""Hand-coded 4x4 edge pairing: short setup search plus known pairing algorithms.

Takes a 4x4 whose centers are solved and pairs all 12 edges without breaking
the centers (stage 2 of the reduction method), with no learned heuristic.

Each round tries every candidate "setup + algorithm":

  setup      0 to `setup_depth` outer turns (U, D, L, R, F, B). Outer turns keep
             the centers solved and paired edges paired; they only move pieces
             into place.
  algorithm  one of a library of standard edge-pairing sequences such as
             "Uw R U R' Uw'" (slice, swap an edge out, slice back), the
             last-two-edges and OLL-parity sequences, their inverses, and all
             of these in each of the 24 cube orientations. Every algorithm in
             the library leaves the centers solved (checked when it is built).

The round keeps the candidate that adds the most paired edges per move (ties:
more edges, then fewer moves) and applies it. Rounds repeat until all 12 edges
are paired. If no candidate adds an edge, a random candidate that loses none is
applied to change the position, and the round is retried.

    pairer = EdgePairer(device="cuda")
    result = pairer.pair(state)     # state: (96,) uint8 with centers solved
    result.solved, result.path
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch

from . import stages
from .moves import compose, move_table
from .notation import parse_sequence

N = 4
OUTER_FACES = "UDLRFB"
OPPOSITE = {"U": "D", "D": "U", "L": "R", "R": "L", "F": "B", "B": "F"}

# Base pairing algorithms. Their inverses and all 24 orientations are added too.
BASE_ALGORITHMS = (
    *stages.CENTER_PRESERVING_MACROS,
    "Uw R U R' F R' F' R Uw'",
    "Uw' L' U' L F' L F L' Uw",
    "Dw R F' U R' F Dw'",
    "Dw' L' F U' L F' Dw",
    stages.OLL_PARITY_ALG,
)


def invert(tokens: list[str]) -> list[str]:
    """The inverse of a move sequence."""
    def inv(t):
        return t[:-1] if t.endswith("'") else t if t.endswith("2") else t + "'"
    return [inv(t) for t in reversed(tokens)]


def simplify(tokens) -> list[str]:
    """Merge adjacent turns of the same layer(s): "Dw Dw" -> "Dw2", "R R'" -> nothing."""
    quarters = {"": 1, "2": 2, "'": 3}
    suffix = {1: "", 2: "2", 3: "'"}
    out: list[tuple[str, int]] = []
    for t in tokens:
        base = t.rstrip("'2")
        q = quarters[t[len(base):]]
        if out and out[-1][0] == base:
            q = (out.pop()[1] + q) % 4
            if q == 0:
                continue
        out.append((base, q))
    return [b + suffix[q] for b, q in out]


def sequence_perm(tokens) -> np.ndarray:
    table = move_table(N)
    perm = np.arange(6 * N * N, dtype=np.int64)
    for token in tokens:
        perm = compose(perm, table[token])
    return perm


@lru_cache(maxsize=None)
def _rotation_token_maps() -> tuple[dict[str, str], ...]:
    """For each whole-cube rotation R, the token map T -> T' with T' = R^-1 T R, so a
    sequence's tokens mapped this way give the sequence seen from that orientation."""
    table = move_table(N)
    by_perm = {p.astype(np.int64).tobytes(): t for t, p in zip(table.tokens, table.perm)}
    maps = []
    for rotation in stages.whole_cube_rotations(N).astype(np.int64):
        inverse = np.argsort(rotation)
        maps.append({t: by_perm[compose(compose(inverse, table[t].astype(np.int64)), rotation).tobytes()]
                     for t in table.tokens})
    return tuple(maps)


@lru_cache(maxsize=None)
def algorithm_library() -> tuple[tuple[str, ...], ...]:
    """Every distinct pairing algorithm: the base list, inverses and 24 orientations,
    as token tuples, deduplicated by permutation. Each keeps centers solved."""
    solved = stages.solved_state(N)
    seen, library = set(), []
    for base in BASE_ALGORITHMS:
        tokens = parse_sequence(base)
        for variant in (tokens, invert(tokens)):
            for mapping in _rotation_token_maps():
                alg = tuple(mapping[t] for t in variant)
                perm = sequence_perm(alg)
                key = perm.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                if not stages.centers_solved(solved[perm]):
                    raise AssertionError(f"pairing algorithm {' '.join(alg)} breaks the centers")
                library.append(alg)
    return tuple(library)


@lru_cache(maxsize=None)
def setup_sequences(depth: int) -> tuple[tuple[str, ...], ...]:
    """Outer-turn sequences of length 0..depth without redundancy: no face turned
    twice in a row, and opposite faces (which commute) only in U/L/F-first order."""
    table = move_table(N)
    outer = [t for t in table.tokens if "w" not in t]
    order = {f: i for i, f in enumerate(OUTER_FACES)}
    sequences, frontier = [()], [()]
    for _ in range(depth):
        grown = []
        for seq in frontier:
            for t in outer:
                if seq:
                    last = seq[-1][0]
                    if t[0] == last or (OPPOSITE[t[0]] == last and order[t[0]] < order[last]):
                        continue
                grown.append(seq + (t,))
        sequences += grown
        frontier = grown
    return tuple(sequences)


@dataclass
class PairingResult:
    solved: bool
    path: list[str] = field(default_factory=list)
    rounds: int = 0
    candidates: int = 0       # setup + algorithm combinations evaluated
    seconds: float = 0.0


class EdgePairer:
    def __init__(self, device: str | torch.device | None = "cpu", setup_depth: int = 3,
                 max_rounds: int = 60, seed: int = 0, chunk: int = 1 << 20):
        self.device = torch.device(device or "cpu")
        self.setups = setup_sequences(setup_depth)
        self.algorithms = algorithm_library()
        self.setup_perms = torch.as_tensor(np.stack([sequence_perm(s) for s in self.setups]),
                                           device=self.device)
        self.alg_perms = torch.as_tensor(np.stack([sequence_perm(a) for a in self.algorithms]),
                                         device=self.device)
        setup_len = torch.tensor([len(s) for s in self.setups], device=self.device)
        alg_len = torch.tensor([len(a) for a in self.algorithms], device=self.device)
        self.lengths = (setup_len[:, None] + alg_len[None, :]).float()   # (S, A)
        self.max_rounds = max_rounds
        self.chunk = chunk
        self.rng = np.random.default_rng(seed)

    def _paired_counts(self, state: torch.Tensor) -> torch.Tensor:
        """Paired edges after every setup + algorithm, (S, A)."""
        after_setup = state[self.setup_perms]                          # (S, 96)
        counts = torch.empty(self.lengths.shape, dtype=torch.long, device=self.device)
        rows = max(1, self.chunk // len(self.algorithms))
        for i in range(0, len(self.setups), rows):
            block = after_setup[i:i + rows][:, self.alg_perms]           # (s, A, 96)
            counts[i:i + rows] = stages.paired_edge_count(block)
        return counts

    def pair(self, state) -> PairingResult:
        began = time.perf_counter()
        state = torch.as_tensor(np.asarray(state, dtype=np.uint8), device=self.device)
        if not bool(stages.centers_solved(state)):
            raise ValueError("edge pairing needs a state with solved centers")
        result = PairingResult(solved=False)
        current = int(stages.paired_edge_count(state))
        while current < 12 and result.rounds < self.max_rounds:
            result.rounds += 1
            counts = self._paired_counts(state)
            result.candidates += counts.numel()
            gain = (counts - current).float()
            if bool((gain > 0).any()):
                score = torch.where(gain > 0, gain / self.lengths, torch.full_like(gain, -1.0))
                # best gain per move; ties: more gain, then fewer moves
                key = score * 1e6 + gain * 1e2 - self.lengths * 1e-2
                flat = int(key.argmax())
            else:
                keep = (gain == 0).nonzero()
                flat_choices = (keep[:, 0] * counts.shape[1] + keep[:, 1]).cpu().numpy()
                flat = int(self.rng.choice(flat_choices))
            s, a = divmod(flat, counts.shape[1])
            moves = list(self.setups[s]) + list(self.algorithms[a])
            state = state[self.setup_perms[s]][self.alg_perms[a]]
            result.path += moves
            current = int(counts[s, a])
        result.path = simplify(result.path)
        result.solved = bool(stages.is_reduced(state))
        result.seconds = time.perf_counter() - began
        return result

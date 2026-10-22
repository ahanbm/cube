"""Batched cube engine on torch tensors (CUDA, MPS or CPU).

States are (B, 6N^2) uint8 colour arrays laid out as in coords.py. Every op is a
gather against the permutation tables from moves.py, so successor states stay on
the device and DAVI can hand them straight to the network.

The NumPy functions in moves.py remain the reference implementation; the tests
check this engine against them.
"""

from __future__ import annotations

import torch

from .coords import num_stickers, solved_state
from .moves import move_table
from .notation import parse_token


def select_device(preferred: str | torch.device | None = None) -> torch.device:
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CubeEngine:
    def __init__(self, n: int, tokens=None, device: str | torch.device | None = None):
        table = move_table(n)
        self.n = n
        self.tokens = tuple(parse_token(t) for t in tokens) if tokens else table.tokens
        self.device = select_device(device)

        perm = torch.as_tensor(table.perm[table.subset(self.tokens)], dtype=torch.long)
        self.perm = perm.to(self.device)                    # (M, S)
        self.perm_flat = self.perm.reshape(-1)              # (M*S,)
        self.num_moves, self.num_stickers = perm.shape
        self._solved = torch.as_tensor(solved_state(n)).to(self.device)

        assert self.num_stickers == num_stickers(n)

    def move_id(self, token: str) -> int:
        return self.tokens.index(parse_token(token))

    def solved(self, batch: int = 1) -> torch.Tensor:
        return self._solved.expand(batch, -1).clone()

    def apply_move(self, states: torch.Tensor, move_ids: torch.Tensor) -> torch.Tensor:
        """Apply one move per row: row i gets move `move_ids[i]`."""
        return states.gather(1, self.perm[move_ids])

    def apply_sequence(self, states: torch.Tensor, tokens) -> torch.Tensor:
        for token in tokens:
            states = states.index_select(1, self.perm[self.move_id(token)])
        return states

    def expand(self, states: torch.Tensor) -> torch.Tensor:
        """Every successor of every state, (B, M, S). The DAVI hot loop."""
        batch = states.shape[0]
        return states.index_select(1, self.perm_flat).view(
            batch, self.num_moves, self.num_stickers
        )

    def is_goal(self, states: torch.Tensor) -> torch.Tensor:
        """Solved up to whole-cube rotation: every face is a single colour.

        Equality with the canonical solved state is wrong here. On a 2x2, and on a
        4x4 with wide moves, sequences like `U D'` are whole-cube rotations, so a
        solved cube is reachable in orientations other than the canonical one.
        """
        faces = states.reshape(*states.shape[:-1], 6, self.n * self.n)
        return (faces == faces[..., :1]).all(dim=-1).all(dim=-1)

    def random_scrambles(
        self,
        batch: int,
        max_depth: int,
        min_depth: int = 0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """States scrambled by a uniform random depth in [min_depth, max_depth].

        Randomness is drawn on the CPU and moved over once, so a given generator
        seed yields identical states on every device. The depth label is the number
        of moves applied, which upper-bounds the true distance to solved.
        """
        if not 0 <= min_depth <= max_depth:
            raise ValueError(f"need 0 <= min_depth <= max_depth, got {min_depth}, {max_depth}")

        depths = torch.randint(min_depth, max_depth + 1, (batch,), generator=generator)
        moves = torch.randint(0, self.num_moves, (max_depth, batch), generator=generator)
        depths, moves = depths.to(self.device), moves.to(self.device)

        states = self.solved(batch)
        for step in range(max_depth):
            active = (depths > step).unsqueeze(1)
            states = torch.where(active, self.apply_move(states, moves[step]), states)
        return states, depths

"""AI Rubik's Cube Solver using Deep Approximate Value Iteration (DAVI) heuristics.

Provides greedy descent and Weighted A* search over the learned CostToGoNet
heuristic to find solution sequences for arbitrary 3x3 states.
"""

from __future__ import annotations

import heapq
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .davi import DaviTrainer
from .encoding import one_hot
from .engine import CubeEngine
from .notation import parse_token

OPPOSITE_FACES = {
    "U": "D", "D": "U",
    "L": "R", "R": "L",
    "F": "B", "B": "F",
}


def parse_move(move: str) -> tuple[str, int]:
    """Parse 'R', 'R2', 'R\'' into (face, quarter_turns in 1..3)."""
    face = move[0]
    if len(move) == 1:
        return face, 1
    if move[1] == "'":
        return face, 3
    if move[1] == "2":
        return face, 2
    return face, 1


def format_move(face: str, amount: int) -> str | None:
    """Format face and quarter_turns back into standard notation."""
    mod = amount % 4
    if mod == 0:
        return None
    if mod == 1:
        return face
    if mod == 2:
        return face + "2"
    if mod == 3:
        return face + "'"
    return None


def simplify_moves(moves: list[str]) -> list[str]:
    """Cancel and combine adjacent or commuting opposite-face moves.
    
    e.g. ['R', 'R'] -> ['R2'], ['R', "R'"] -> [], ['R', 'L', "R'"] -> ['L']
    """
    if not moves:
        return []

    current = [m for m in moves if m]
    changed = True

    while changed:
        changed = False
        result: list[str] = []

        for move in current:
            if not result:
                result.append(move)
                continue

            prev = result[-1]
            p1_face, p1_amt = parse_move(prev)
            p2_face, p2_amt = parse_move(move)

            if p1_face == p2_face:
                result.pop()
                combined = format_move(p1_face, p1_amt + p2_amt)
                if combined is not None:
                    result.append(combined)
                changed = True
            elif len(result) >= 2 and OPPOSITE_FACES.get(p1_face) == p2_face:
                prev_prev = result[-2]
                p0_face, p0_amt = parse_move(prev_prev)
                if p0_face == p2_face:
                    # Commute: p0 and p2 are on the same face, with p1 on the opposite face
                    result.pop()  # remove prev
                    result.pop()  # remove prev_prev
                    combined = format_move(p0_face, p0_amt + p2_amt)
                    if combined is not None:
                        result.append(combined)
                    result.append(prev)
                    changed = True
                else:
                    result.append(move)
            else:
                result.append(move)

        current = result

    return current


class CubeSolver:
    _instance: CubeSolver | None = None

    def __init__(self, checkpoint_path: str | Path = "runs/3x3-l40-120k/checkpoint.pt", device: str = "cpu"):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        self.trainer = DaviTrainer.from_checkpoint(self.checkpoint_path, device=self.device)
        self.engine: CubeEngine = self.trainer.engine
        self.net = self.trainer.net.eval()
        for param in self.net.parameters():
            param.requires_grad_(False)

    @classmethod
    def get_instance(cls, checkpoint_path: str | Path = "runs/3x3-l40-120k/checkpoint.pt", device: str = "cpu") -> CubeSolver:
        if cls._instance is None or cls._instance.checkpoint_path != Path(checkpoint_path):
            cls._instance = cls(checkpoint_path, device=device)
        return cls._instance

    def to_tensor(self, state: torch.Tensor | np.ndarray | list[int]) -> torch.Tensor:
        """Convert state input into a (1, 54) uint8 tensor on device."""
        if isinstance(state, torch.Tensor):
            t = state.to(dtype=torch.uint8, device=self.device)
        elif isinstance(state, np.ndarray):
            t = torch.from_numpy(state).to(dtype=torch.uint8, device=self.device)
        elif isinstance(state, (list, tuple)):
            t = torch.tensor(state, dtype=torch.uint8, device=self.device)
        else:
            raise TypeError(f"Unsupported state type: {type(state)}")

        if t.ndim == 1:
            t = t.unsqueeze(0)
        return t

    @torch.no_grad()
    def evaluate(self, state: torch.Tensor | np.ndarray | list[int]) -> float:
        """Estimate the cost-to-go J(s) for a state."""
        st = self.to_tensor(state)
        if self.engine.is_goal(st).item():
            return 0.0
        cost = self.net(one_hot(st)).item()
        return max(0.0, float(cost))

    @torch.no_grad()
    def solve_greedy(self, state: torch.Tensor, max_steps: int = 30) -> tuple[bool, list[str]]:
        """Follow argmin cost-to-go from state. Returns (solved, moves)."""
        current = state.clone()
        moves: list[str] = []
        visited = {current[0].cpu().numpy().tobytes(): 0}

        for step in range(max_steps):
            if self.engine.is_goal(current).item():
                return True, moves

            succ = self.engine.expand(current)  # (1, num_moves, 54)
            costs = self.net(one_hot(succ.squeeze(0)))  # (num_moves,)
            costs = costs.masked_fill(self.engine.is_goal(succ).squeeze(0), float("-inf"))
            best_idx = int(costs.argmin().item())

            current = succ[0, best_idx : best_idx + 1]
            moves.append(self.engine.tokens[best_idx])

            if self.engine.is_goal(current).item():
                return True, moves

            key = current[0].cpu().numpy().tobytes()
            if key in visited:
                # Cycle detected
                return False, moves
            visited[key] = step + 1

        return self.engine.is_goal(current).item(), moves

    @torch.no_grad()
    def solve_astar(
        self,
        state: torch.Tensor,
        weight: float = 1.2,
        max_expansions: int = 1500,
    ) -> tuple[bool, list[str], int]:
        """Weighted A* search guided by CostToGoNet. Returns (solved, moves, expansions)."""
        if self.engine.is_goal(state).item():
            return True, [], 0

        h0 = self.net(one_hot(state)).item()
        init_bytes = state[0].cpu().numpy().tobytes()

        # Priority queue entries: (f_score, g_score, counter, state_tensor, moves_list)
        frontier: list[tuple[float, int, int, torch.Tensor, list[str]]] = [
            (weight * h0, 0, 0, state[0], [])
        ]
        visited: dict[bytes, int] = {init_bytes: 0}

        counter = 0
        expansions = 0

        while frontier and expansions < max_expansions:
            f, g, _, curr_state, path = heapq.heappop(frontier)
            expansions += 1

            curr_batch = curr_state.unsqueeze(0)
            succ = self.engine.expand(curr_batch).squeeze(0)  # (18, 54)
            is_goal = self.engine.is_goal(succ)

            # Goal check immediate return
            if is_goal.any():
                goal_idx = int(is_goal.nonzero()[0].item())
                return True, path + [self.engine.tokens[goal_idx]], expansions

            costs = self.net(one_hot(succ)).tolist()
            new_g = g + 1

            for m_idx in range(self.engine.num_moves):
                succ_state = succ[m_idx]
                s_bytes = succ_state.cpu().numpy().tobytes()

                if s_bytes in visited and visited[s_bytes] <= new_g:
                    continue
                visited[s_bytes] = new_g

                h = max(0.0, costs[m_idx])
                counter += 1
                heapq.heappush(
                    frontier,
                    (new_g + weight * h, new_g, counter, succ_state, path + [self.engine.tokens[m_idx]]),
                )

        return False, [], expansions

    def solve(
        self,
        state: torch.Tensor | np.ndarray | list[int],
        method: str = "auto",
        max_steps: int = 35,
        weight: float = 1.2,
        max_expansions: int = 1500,
    ) -> dict[str, Any]:
        """Solve arbitrary cube state.

        Methods:
          - 'greedy': pure greedy descent (fastest, solves depths <= 8 consistently).
          - 'astar': Weighted A* search (high completeness up to depth 14+).
          - 'auto': tries greedy first (max 25 steps); falls back to A* if greedy cycles.
        """
        start_time = time.perf_counter()
        st = self.to_tensor(state)

        # Check if already solved
        if self.engine.is_goal(st).item():
            return {
                "success": True,
                "moves": [],
                "steps": 0,
                "method_used": "already_solved",
                "expansions": 0,
                "predicted_cost": 0.0,
                "time_ms": round((time.perf_counter() - start_time) * 1000, 2),
            }

        pred_cost = round(self.evaluate(st), 2)
        method_used = method
        expansions = 0
        success = False
        moves: list[str] = []

        if method == "greedy":
            success, raw_moves = self.solve_greedy(st, max_steps=max_steps)
            moves = simplify_moves(raw_moves) if success else raw_moves
            expansions = len(moves)

        elif method == "astar":
            success, raw_moves, expansions = self.solve_astar(
                st, weight=weight, max_expansions=max_expansions
            )
            moves = simplify_moves(raw_moves)

        elif method == "auto":
            # Stage 1: Try quick greedy descent (up to 25 steps)
            g_success, g_moves = self.solve_greedy(st, max_steps=25)
            if g_success:
                success = True
                moves = simplify_moves(g_moves)
                method_used = "greedy"
                expansions = len(moves)
            else:
                # Stage 2: Fallback to Weighted A*
                method_used = "astar (fallback)"
                success, a_moves, expansions = self.solve_astar(
                    st, weight=weight, max_expansions=max_expansions
                )
                moves = simplify_moves(a_moves)
        else:
            raise ValueError(f"Unknown method '{method}', expected 'greedy', 'astar', or 'auto'.")

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "success": success,
            "moves": moves,
            "steps": len(moves),
            "method_used": method_used,
            "expansions": expansions,
            "predicted_cost": pred_cost,
            "time_ms": elapsed_ms,
        }

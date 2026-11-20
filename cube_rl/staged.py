"""Staged 4x4 solver: centers, then edge pairing, then parity, then finish as a 3x3.

Each search stage is one Batch Weighted A* run (search.bwas) with that stage's
goal test from stages.py:

  1. centers  all 36 moves, until centers_solved
  2. edges    all 36 moves, until is_reduced (centers solved and edges paired)
  3. parity   fix_parity(): fixed move sequences, no search
  4. finish   the 18 outer moves on the equivalent 3x3, until solved in any
              orientation. Outer turns act identically on a reduced 4x4 and its
              3x3 projection, so the path applies to the 4x4 unchanged.

Heuristics are pluggable per stage. Until trained stage networks exist, the
defaults are hand-written: misplaced center stickers (stage 1), that plus
unpaired wing stickers (stage 2), and misplaced stickers on the 3x3 (finish).
A trained 3x3 cost-to-go checkpoint can drive the finish stage directly.

    python -m cube_rl.staged --depth 6 --count 5
    python -m cube_rl.staged --depth 20 --finish-checkpoint runs/3x3-l40-120k/checkpoint.pt
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from . import stages
from .davi import DaviTrainer
from .encoding import NUM_COLOURS
from .engine import CubeEngine
from .heuristics import misplaced_heuristic
from .search import Heuristic, bwas, net_heuristic


# --- hand-written stage heuristics ---------------------------------------------

def _between_faces(engine: CubeEngine, stickers: np.ndarray) -> int:
    """Most of `stickers` that any one move carries onto a different face."""
    face = torch.arange(engine.num_stickers) // (engine.n * engine.n)
    perm = engine.perm.cpu()
    index = torch.as_tensor(stickers)
    return int((face[perm[:, index]] != face[index]).sum(dim=1).max())


def centers_heuristic(engine: CubeEngine) -> Heuristic:
    """Center stickers not matching their face's most common center colour, scaled
    by the most centers one move carries between faces."""
    index = torch.as_tensor(stages.center_indices(), device=engine.device)
    divisor = float(_between_faces(engine, stages.center_indices()))

    def heuristic(states: torch.Tensor) -> torch.Tensor:
        faces = states[:, index].reshape(states.shape[0], 6, 4).long()
        most_common = F.one_hot(faces, NUM_COLOURS).sum(dim=2).max(dim=2).values
        return (4 - most_common).sum(dim=1).float() / divisor

    return heuristic


def edges_heuristic(engine: CubeEngine) -> Heuristic:
    """The centers estimate plus wing stickers that don't match their partner,
    scaled the same way. A placeholder until a stage-2 network is trained."""
    centers = centers_heuristic(engine)
    wings = torch.as_tensor(stages.wing_indices(), device=engine.device)
    partners = torch.as_tensor(stages.wing_partners(), device=engine.device)
    divisor = float(_between_faces(engine, stages.wing_indices()))

    def heuristic(states: torch.Tensor) -> torch.Tensor:
        unpaired = (states[:, wings] != states[:, partners]).sum(dim=1).float()
        return centers(states) + unpaired / divisor

    return heuristic


# --- the solver ----------------------------------------------------------------

@dataclass
class StageResult:
    name: str
    solved: bool
    path: list[str]
    nodes: int = 0
    seconds: float = 0.0


@dataclass
class StagedResult:
    solved: bool
    path: list[str] = field(default_factory=list)
    stages: list[StageResult] = field(default_factory=list)

    @property
    def failed_stage(self) -> str | None:
        return next((s.name for s in self.stages if not s.solved), None)


@dataclass
class SearchSettings:
    weight: float = 0.6
    batch_size: int = 100
    max_nodes: int = 200_000
    time_limit: float | None = 60.0


class StagedSolver:
    def __init__(
        self,
        device: str | None = "cpu",
        centers: Heuristic | None = None,
        edges: Heuristic | None = None,
        finish: Heuristic | None = None,
        settings: SearchSettings | None = None,
    ):
        self.engine4 = CubeEngine(4, device=device)
        self.engine3 = CubeEngine(3, device=device)
        self.device = self.engine4.device
        self.heuristics = {
            "centers": centers or centers_heuristic(self.engine4),
            "edges": edges or edges_heuristic(self.engine4),
            "finish": finish or misplaced_heuristic(self.engine3),
        }
        self.settings = settings or SearchSettings()

    @classmethod
    def with_finish_checkpoint(cls, path, device: str | None = "cpu", **kwargs) -> "StagedSolver":
        """Use a trained 3x3 DAVI checkpoint as the finish-stage heuristic."""
        return cls.from_checkpoints(finish=path, device=device, **kwargs)

    @classmethod
    def from_checkpoints(
        cls,
        *,
        centers=None,
        edges=None,
        finish=None,
        device: str | None = "cpu",
        **kwargs,
    ) -> "StagedSolver":
        """Load trained DAVI checkpoints for any subset of stages."""
        if centers is not None:
            trainer = DaviTrainer.from_checkpoint(centers, device=device)
            if trainer.config.n != 4 or trainer.config.stage != "centers":
                raise ValueError(
                    f"centers stage needs a 4x4 stage='centers' network, "
                    f"got N={trainer.config.n}, stage={trainer.config.stage!r}"
                )
            trainer.net.eval()
            kwargs["centers"] = net_heuristic(trainer.net, view=trainer.view)
        if edges is not None:
            trainer = DaviTrainer.from_checkpoint(edges, device=device)
            if trainer.config.n != 4 or trainer.config.stage != "edges":
                raise ValueError(
                    f"edges stage needs a 4x4 stage='edges' network, "
                    f"got N={trainer.config.n}, stage={trainer.config.stage!r}"
                )
            trainer.net.eval()
            kwargs["edges"] = net_heuristic(trainer.net, view=trainer.view)
        if finish is not None:
            trainer = DaviTrainer.from_checkpoint(finish, device=device)
            if trainer.config.n != 3 or trainer.config.stage is not None:
                raise ValueError(f"finish stage needs a 3x3 network, got N={trainer.config.n}")
            trainer.net.eval()
            kwargs["finish"] = net_heuristic(trainer.net, view=trainer.view)
        return cls(device=device, **kwargs)

    def _search(self, name, engine, start, goal=None) -> StageResult:
        s = self.settings
        found = bwas(
            engine, torch.as_tensor(start, device=self.device), self.heuristics[name],
            goal=goal, weight=s.weight, batch_size=s.batch_size,
            max_nodes=s.max_nodes, time_limit=s.time_limit,
        )
        return StageResult(name, found.solved, list(found.path), found.nodes_generated, found.seconds)

    def _apply(self, state: np.ndarray, path: list[str]) -> np.ndarray:
        tensor = torch.as_tensor(state, device=self.device)[None]
        return self.engine4.apply_sequence(tensor, path)[0].cpu().numpy()

    def solve(self, state) -> StagedResult:
        """Solve one 4x4 state, (96,) uint8. Every stage's end state is re-checked."""
        state = np.asarray(state, dtype=np.uint8)
        result = StagedResult(solved=False)

        for name, goal in (("centers", stages.centers_solved), ("edges", stages.is_reduced)):
            stage = self._search(name, self.engine4, state, goal=goal)
            result.stages.append(stage)
            if not stage.solved:
                return result
            state = self._apply(state, stage.path)
            assert goal(state), f"{name} search returned a path that misses its goal"
            result.path += stage.path

        began = time.perf_counter()
        state, parity_moves = stages.fix_parity(state)
        result.stages.append(StageResult("parity", True, parity_moves, 0, time.perf_counter() - began))
        result.path += parity_moves

        stage = self._search("finish", self.engine3, stages.to_3x3(state))
        result.stages.append(stage)
        if not stage.solved:
            return result
        state = self._apply(state, stage.path)
        result.path += stage.path

        result.solved = bool(self.engine4.is_goal(torch.as_tensor(state)[None])[0])
        assert result.solved, "finish stage solved the 3x3 but not the 4x4"
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Solve random 4x4 scrambles in stages.")
    parser.add_argument("--depth", type=int, default=6, help="random moves per scramble")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--centers-checkpoint", help="trained 4x4 stage-1 (centers) DAVI checkpoint")
    parser.add_argument("--edges-checkpoint", help="trained 4x4 stage-2 (edges) DAVI checkpoint")
    parser.add_argument("--finish-checkpoint", help="trained 3x3 DAVI checkpoint for the finish stage")
    parser.add_argument("--weight", type=float, default=SearchSettings.weight)
    parser.add_argument("--batch-size", type=int, default=SearchSettings.batch_size)
    parser.add_argument("--max-nodes", type=int, default=SearchSettings.max_nodes)
    parser.add_argument("--time-limit", type=float, default=SearchSettings.time_limit)
    args = parser.parse_args(argv)

    settings = SearchSettings(args.weight, args.batch_size, args.max_nodes, args.time_limit)
    solver = StagedSolver.from_checkpoints(
        centers=args.centers_checkpoint,
        edges=args.edges_checkpoint,
        finish=args.finish_checkpoint,
        device=args.device,
        settings=settings,
    )

    generator = torch.Generator().manual_seed(args.seed)
    states, _ = solver.engine4.random_scrambles(args.count, args.depth, min_depth=args.depth, generator=generator)
    solved = 0
    for i, state in enumerate(states.cpu().numpy()):
        result = solver.solve(state)
        solved += result.solved
        parts = "  ".join(f"{s.name} {len(s.path)}mv/{s.seconds:.1f}s" + ("" if s.solved else " FAILED")
                          for s in result.stages)
        print(f"cube {i}: {'solved' if result.solved else 'unsolved'} in {len(result.path)} moves | {parts}")
    print(f"solved {solved}/{args.count} scrambles of depth {args.depth}")


if __name__ == "__main__":
    main()

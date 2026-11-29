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
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import stages
from .davi import DaviTrainer
from .edge_pairing import EdgePairer
from .encoding import NUM_COLOURS
from .engine import CubeEngine
from .heuristics import misplaced_heuristic
from .moves import move_table
from .search import Heuristic, beam_search, bwas, net_heuristic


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

@lru_cache(maxsize=None)
def _rotation_move_maps_3x3() -> tuple[np.ndarray, tuple[dict[str, str], ...]]:
    """The 24 whole-cube rotations R of a 3x3 (sticker permutations) and, for each, the
    map from a move t' on the rotated cube s[R] to the move t on s with s[t][R] == s[R][t']."""
    table = move_table(3)
    rotations = stages.whole_cube_rotations(3).astype(np.int64)
    by_perm = {p.astype(np.int64).tobytes(): t for t, p in zip(table.tokens, table.perm)}
    maps = tuple(
        {t: by_perm[rotation[table[t].astype(np.int64)][np.argsort(rotation)].tobytes()]
         for t in table.tokens}
        for rotation in rotations
    )
    return rotations, maps


def orient_3x3(state3: np.ndarray) -> tuple[np.ndarray, dict[str, str]]:
    """Rotate a 3x3 so its centers read U..B = 0..5, the orientation the 3x3 networks
    were trained in. Returns the rotated state and the map that turns moves found on it
    into moves for the original state (a reduced 4x4's centers can face any way)."""
    rotations, maps = _rotation_move_maps_3x3()
    centers = np.arange(6) * 9 + 4
    for rotation, mapping in zip(rotations, maps):
        if np.array_equal(state3[rotation][centers], np.arange(6)):
            return state3[rotation], mapping
    raise ValueError("centers are not in a real cube's colour layout")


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
    method: str = "bwas"         # "bwas" (Batch Weighted A*) or "beam" (search.beam_search)
    beam_width: int = 100_000
    beam_steps: int = 100

    def __post_init__(self):
        if self.method not in ("bwas", "beam"):
            raise ValueError(f"method must be 'bwas' or 'beam', got {self.method!r}")


def edge_stage_names(targets) -> list[str]:
    """Stage names for an edges split: ["edges"] for the single full stage (12,),
    else "edges4", "edges8", ... one per target."""
    targets = tuple(targets)
    return ["edges"] if targets == (12,) else [f"edges{k}" for k in targets]


def _check_edge_targets(targets) -> tuple[int, ...]:
    targets = tuple(int(k) for k in targets)
    if not targets or targets[-1] != 12 or list(targets) != sorted(set(targets)) or targets[0] < 1:
        raise ValueError(f"edge targets must rise strictly from 1+ and end at 12, got {targets}")
    return targets


class StagedSolver:
    def __init__(
        self,
        device: str | None = "cpu",
        centers: Heuristic | None = None,
        edges: Heuristic | list | tuple | None = None,
        finish: Heuristic | None = None,
        settings: SearchSettings | None = None,
        edge_targets=(12,),
        edges_settings: SearchSettings | None = None,
        finish_settings: SearchSettings | None = None,
        edge_pairer: EdgePairer | None = None,
    ):
        """`edge_targets` splits stage 2 into sub-stages: (4, 8, 12) pairs any 4
        edges, then any 8, then all 12, each with centers kept solved. `edges` is
        one heuristic per sub-stage (a single one is used for all; None entries
        fall back to the hand-written one). `edges_settings`, if given, replaces
        `settings` for the edges sub-stages, and `finish_settings` for the finish.
        `edge_pairer`, if given, replaces the edges search with the hand-coded pairer
        (one stage named "edges"; `edges` and `edge_targets` are then ignored)."""
        self.engine4 = CubeEngine(4, device=device)
        self.engine3 = CubeEngine(3, device=device)
        self.device = self.engine4.device
        self.edge_targets = _check_edge_targets(edge_targets)
        self.edge_stages = edge_stage_names(self.edge_targets)
        if edges is None or callable(edges):
            edges = [edges] * len(self.edge_targets)
        if len(edges) != len(self.edge_targets):
            raise ValueError(f"{len(edges)} edges heuristics for {len(self.edge_targets)} edge targets")
        self.heuristics = {
            "centers": centers or centers_heuristic(self.engine4),
            **{name: h or edges_heuristic(self.engine4) for name, h in zip(self.edge_stages, edges)},
            "finish": finish or misplaced_heuristic(self.engine3),
        }
        self.settings = settings or SearchSettings()
        self.edges_settings = edges_settings or self.settings
        self.finish_settings = finish_settings or self.settings
        self.edge_pairer = edge_pairer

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
            targets = _check_edge_targets(kwargs.get("edge_targets", (12,)))
            paths = [edges] if isinstance(edges, (str, Path)) else list(edges)
            if len(paths) != len(targets):
                raise ValueError(f"{len(paths)} edges checkpoints for edge targets {targets}")
            heuristics = []
            for path, k in zip(paths, targets):
                if path is None or str(path) == "none":
                    heuristics.append(None)
                    continue
                trainer = DaviTrainer.from_checkpoint(path, device=device)
                if trainer.config.n != 4 or trainer.config.stage != "edges":
                    raise ValueError(
                        f"edges stage needs a 4x4 stage='edges' network, "
                        f"got N={trainer.config.n}, stage={trainer.config.stage!r}"
                    )
                trained_for = trainer.config.edges_target or 12
                if trained_for != k:
                    raise ValueError(f"{path} was trained to pair {trained_for} edges, "
                                     f"but its sub-stage pairs {k}")
                trainer.net.eval()
                heuristics.append(net_heuristic(trainer.net, view=trainer.view))
            kwargs["edges"] = heuristics
        if finish is not None:
            trainer = DaviTrainer.from_checkpoint(finish, device=device)
            if trainer.config.n != 3 or trainer.config.stage is not None:
                raise ValueError(f"finish stage needs a 3x3 network, got N={trainer.config.n}")
            trainer.net.eval()
            kwargs["finish"] = net_heuristic(trainer.net, view=trainer.view)
        return cls(device=device, **kwargs)

    def _search(self, name, engine, start, goal=None) -> StageResult:
        s = (self.edges_settings if name in self.edge_stages
             else self.finish_settings if name == "finish" else self.settings)
        start = torch.as_tensor(start, device=self.device)
        if s.method == "beam":
            found = beam_search(engine, start, self.heuristics[name], goal=goal, width=s.beam_width,
                                max_steps=s.beam_steps, time_limit=s.time_limit)
        else:
            found = bwas(engine, start, self.heuristics[name], goal=goal, weight=s.weight,
                         batch_size=s.batch_size, max_nodes=s.max_nodes, time_limit=s.time_limit)
        return StageResult(name, found.solved, list(found.path), found.nodes_generated, found.seconds)

    def _apply(self, state: np.ndarray, path: list[str]) -> np.ndarray:
        tensor = torch.as_tensor(state, device=self.device)[None]
        return self.engine4.apply_sequence(tensor, path)[0].cpu().numpy()

    def solve(self, state) -> StagedResult:
        """Solve one 4x4 state, (96,) uint8. Every stage's end state is re-checked."""
        state = np.asarray(state, dtype=np.uint8)
        result = StagedResult(solved=False)

        searches = [("centers", stages.centers_solved)] + [
            (name, stages.is_reduced if k == 12 else stages.edges_at_least(k))
            for name, k in zip(self.edge_stages, self.edge_targets)
        ]
        if self.edge_pairer is not None:
            searches = [searches[0], ("edges", stages.is_reduced)]
        for name, goal in searches:
            if name == "edges" and self.edge_pairer is not None:
                paired = self.edge_pairer.pair(state)
                stage = StageResult(name, paired.solved, paired.path, paired.candidates, paired.seconds)
            else:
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

        oriented, to_original = orient_3x3(stages.to_3x3(state))
        stage = self._search("finish", self.engine3, oriented)
        stage.path = [to_original[t] for t in stage.path]
        result.stages.append(stage)
        if not stage.solved:
            return result
        state = self._apply(state, stage.path)
        result.path += stage.path

        result.solved = bool(self.engine4.is_goal(torch.as_tensor(state)[None])[0])
        assert result.solved, "finish stage solved the 3x3 but not the 4x4"
        return result


def add_solver_arguments(parser: argparse.ArgumentParser) -> None:
    """Checkpoint and search options shared by this CLI and eval_staged."""
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--centers-checkpoint", help="trained 4x4 stage-1 (centers) DAVI checkpoint")
    parser.add_argument("--edges-checkpoint", nargs="+",
                        help="trained 4x4 stage-2 (edges) DAVI checkpoint(s), one per --edge-targets "
                             "entry; 'none' uses the hand-written heuristic for that sub-stage")
    parser.add_argument("--edge-targets", type=int, nargs="+", default=[12],
                        help="split edge pairing into sub-stages, e.g. 4 8 10 12 (default: 12)")
    parser.add_argument("--edges-method", choices=("search", "pairer"), default="search",
                        help="edges stage: network/heuristic search, or the hand-coded pairer "
                             "(edge_pairing.py; ignores --edges-checkpoint and --edge-targets)")
    parser.add_argument("--pairer-setup-depth", type=int, default=3,
                        help="outer turns tried before each pairing algorithm (--edges-method pairer)")
    parser.add_argument("--finish-checkpoint", help="trained 3x3 DAVI checkpoint for the finish stage")
    parser.add_argument("--search", choices=("bwas", "beam"), default=SearchSettings.method,
                        help="search for every stage")
    parser.add_argument("--edges-search", choices=("bwas", "beam"),
                        help="search for the edges sub-stages (default: --search)")
    parser.add_argument("--finish-search", choices=("bwas", "beam"),
                        help="search for the 3x3 finish (default: --search)")
    parser.add_argument("--weight", type=float, default=SearchSettings.weight)
    parser.add_argument("--batch-size", type=int, default=SearchSettings.batch_size)
    parser.add_argument("--max-nodes", type=int, default=SearchSettings.max_nodes)
    parser.add_argument("--time-limit", type=float, default=SearchSettings.time_limit,
                        help="seconds per stage")
    parser.add_argument("--beam-width", type=int, default=SearchSettings.beam_width)
    parser.add_argument("--beam-steps", type=int, default=SearchSettings.beam_steps)


def solver_from_args(args: argparse.Namespace) -> "StagedSolver":
    def settings(method):
        return SearchSettings(args.weight, args.batch_size, args.max_nodes, args.time_limit,
                              method, args.beam_width, args.beam_steps)

    edges = args.edges_checkpoint
    pairer = None
    if args.edges_method == "pairer":
        edges, pairer = None, EdgePairer(args.device, setup_depth=args.pairer_setup_depth)
        args.edge_targets = [12]
    if edges is not None and len(edges) == 1 and len(args.edge_targets) > 1:
        raise SystemExit("give one --edges-checkpoint per --edge-targets entry ('none' for hand-written)")
    return StagedSolver.from_checkpoints(
        centers=args.centers_checkpoint,
        edges=edges,
        finish=args.finish_checkpoint,
        device=args.device,
        settings=settings(args.search),
        edges_settings=settings(args.edges_search or args.search),
        finish_settings=settings(args.finish_search or args.search),
        edge_targets=args.edge_targets,
        edge_pairer=pairer,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Solve random 4x4 scrambles in stages.")
    parser.add_argument("--depth", type=int, default=6, help="random moves per scramble")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    add_solver_arguments(parser)
    args = parser.parse_args(argv)
    solver = solver_from_args(args)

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

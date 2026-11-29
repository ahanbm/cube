"""Deep Approximate Value Iteration (DAVI), as in DeepCubeA.

Each iteration:
  1. scramble a batch of solved cubes by uniform random depths in [1, K]
  2. target y(s) = 0 if s is solved, else min over moves a of 1 + J_target(a(s)),
     with J_target forced to 0 on solved successors
  3. regress the online net J onto y with MSE

Every `update_check_interval` iterations the frozen target net is replaced by the
online net, but only if the fit since the last check is good enough. Each
replacement is one sweep of value iteration, so the learned horizon grows by
about one move per target update: a 2x2 (max distance 11) needs at least that
many updates before its deepest states are valued right.

"Good enough" is DeepCubeA's absolute rule by default: mean MSE below
`update_threshold`. That gets harder to meet as values grow, and stalled a first
2x2 run at 7 updates. Setting `update_rel_threshold` replaces it with
RMSE / mean target, a tolerance that scales with the size of the values.
"""

from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import torch
import torch.nn.functional as F

from .encoding import input_dim, one_hot
from .engine import CubeEngine
from .model import CostToGoNet


SUPPORTED_STAGES = frozenset({"centers", "edges"})

# Stage-2 evaluation: centers-solved cubes after this many center-preserving steps.
# About 300 steps already leave wing pairing as mixed as a real post-centers cube
# (~17% of wings paired), so 1000 stands in for "fully scrambled edges".
STAGE2_EVAL_LENGTHS = (5, 10, 25, 50, 100, 300, 1000)
STAGE2_GREEDY_STEPS = 100
SEARCH_EVAL_LENGTH = 1000


@dataclass
class DaviConfig:
    n: int = 2
    stage: str | None = None                # None = full cube; "centers" = stage 1; "edges" = stage 2
    tokens: tuple[str, ...] | None = None   # default: the full standard move set
    device: str | None = None               # default: cuda -> mps -> cpu
    seed: int = 0
    matmul_precision: str = "high"          # for CUDA/Tensor Cores: "highest", "high" (TF32), or "medium"

    batch_size: int = 10_000
    max_scramble: int = 15                  # K; 2x2 max distance is 11 (HTM)
    stage2_max_scramble: int | None = field(  # stage="edges": depth cap for the centers-solved
        default=None, metadata={"type": int}  # half of each batch; None = max_scramble
    )
    stage2_fraction: float = 0.5            # stage="edges": share of each batch with centers solved
    edges_target: int | None = field(       # stage="edges": goal is centers solved and at least
        default=None, metadata={"type": int}  # this many of 12 edges paired; None = all 12
    )
    target_chunk: int = 0                   # states per target forward pass; 0 = whole batch

    hidden1: int = 1000
    hidden2: int = 500
    num_blocks: int = 2

    iterations: int = 5_000
    lr: float = 1e-3
    lr_decay: float = 0.9999993             # per iteration, as in DeepCubeA

    update_check_interval: int = 200
    update_threshold: float = 0.05                 # absolute mean MSE, as in DeepCubeA
    update_rel_threshold: float | None = field(    # if set, replaces the absolute rule:
        default=None, metadata={"type": float}     # sync when RMSE / mean target is below it
    )

    log_interval: int = 50
    eval_interval: int = 500                # 0 disables periodic evaluation
    eval_per_depth: int = 100
    search_eval_interval: int = 0           # BWAS on SEARCH_EVAL_LENGTH-step scrambles; 0 = off
                                            # (stage="edges": center-preserving steps)
    search_eval_count: int = 10
    search_eval_max_nodes: int = 2_000_000
    checkpoint_interval: int = 1_000        # 0 disables periodic checkpoints
    run_dir: str = "runs/davi"

    def __post_init__(self):
        if self.tokens is not None:
            self.tokens = tuple(self.tokens)
        if self.stage is not None:
            if self.stage not in SUPPORTED_STAGES:
                raise ValueError(
                    f"unsupported stage {self.stage!r}; expected one of {sorted(SUPPORTED_STAGES)}"
                )
            if self.n != 4:
                raise ValueError(f"stage {self.stage!r} is only defined for N=4, got N={self.n}")
        if self.edges_target is not None:
            if self.stage != "edges":
                raise ValueError("edges_target needs stage='edges'")
            if not 1 <= self.edges_target <= 12:
                raise ValueError(f"edges_target must be 1-12, got {self.edges_target}")


def _resolve_stage(stage: str | None, engine: CubeEngine, edges_target: int | None = None):
    """Return (goal_fn, view_fn, num_input_stickers) for `stage`."""
    if stage is None:
        return engine.is_goal, None, engine.num_stickers
    if stage == "centers":
        from . import stages
        return stages.centers_solved, stages.center_view, len(stages.center_indices())
    if stage == "edges":
        from . import stages
        goal = stages.is_reduced if edges_target in (None, 12) else stages.edges_at_least(edges_target)
        return goal, stages.edge_view, len(stages._edge_view_indices())
    raise ValueError(f"unsupported stage {stage!r}")


@torch.no_grad()
def compute_targets(
    engine: CubeEngine,
    net,
    states: torch.Tensor,
    chunk: int = 0,
    *,
    goal=None,
    view=None,
) -> torch.Tensor:
    """One-step Bellman targets, (B,). `net` is evaluated in eval mode.

    Network outputs are clamped at zero: cost-to-go cannot be negative, and an
    untrained net would otherwise push early targets below one move.
    """
    was_training = net.training
    net.eval()
    goal = goal or engine.is_goal
    encode = (lambda x: one_hot(view(x))) if view is not None else one_hot
    try:
        chunk = chunk or states.shape[0]
        targets = []
        for start in range(0, states.shape[0], chunk):
            batch = states[start:start + chunk]
            successors = engine.expand(batch)
            b, m, s = successors.shape
            costs = net(encode(successors.reshape(b * m, s))).view(b, m).clamp_min(0)
            costs = costs.masked_fill(goal(successors), 0.0)
            y = (1.0 + costs.min(dim=1).values).masked_fill(goal(batch), 0.0)
            targets.append(y)
        return torch.cat(targets)
    finally:
        net.train(was_training)


@torch.no_grad()
def greedy_solve(
    engine: CubeEngine,
    net,
    states: torch.Tensor,
    max_steps: int,
    *,
    goal=None,
    view=None,
):
    """Follow argmin cost-to-go from each state. Returns (solved, steps), both (B,).

    A sanity check that the heuristic carries usable signal, not the real solver —
    that is Batch Weighted A*. Greedy descent can cycle; a cycle counts as a failure.
    """
    was_training = net.training
    net.eval()
    goal = goal or engine.is_goal
    encode = (lambda x: one_hot(view(x))) if view is not None else one_hot
    try:
        states = states.clone()
        solved = goal(states)
        steps = torch.zeros(states.shape[0], dtype=torch.long, device=states.device)
        for _ in range(max_steps):
            active = (~solved).nonzero().squeeze(1)
            if active.numel() == 0:
                break
            successors = engine.expand(states[active])
            b, m, s = successors.shape
            costs = net(encode(successors.reshape(b * m, s))).view(b, m)
            costs = costs.masked_fill(goal(successors), float("-inf"))
            chosen = successors[torch.arange(b, device=states.device), costs.argmin(dim=1)]
            states[active] = chosen
            steps[active] += 1
            solved[active] = goal(chosen)
        return solved, steps
    finally:
        net.train(was_training)


class DaviTrainer:
    def __init__(self, config: DaviConfig):
        self.config = config
        torch.manual_seed(config.seed)

        self.engine = CubeEngine(config.n, tokens=config.tokens, device=config.device)
        self.device = self.engine.device
        self.goal, self.view, self.view_stickers = _resolve_stage(config.stage, self.engine, config.edges_target)
        self._stage2_perms = self._build_stage2_perms() if config.stage == "edges" else None

        if self.device.type == "cuda" and self.config.matmul_precision:
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision(self.config.matmul_precision)

        self.net = CostToGoNet(
            input_dim(self.view_stickers), config.hidden1, config.hidden2, config.num_blocks
        ).to(self.device)
        self.target_net = copy.deepcopy(self.net).eval()
        for p in self.target_net.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=config.lr)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=config.lr_decay)
        self.generator = torch.Generator().manual_seed(config.seed)

        self.iteration = 0
        self.target_updates = 0
        self._check_sum = torch.zeros((), device=self.device)
        self._check_target_sum = torch.zeros((), device=self.device)
        self._check_count = 0
        self.stop_requested = False   # set from a signal handler; train() checkpoints and returns

        self.eval_states, self.eval_depths = self._build_eval_set()
        search_generator = torch.Generator().manual_seed(self.config.seed + 30_000)
        if self._stage2_perms is not None:
            self.stage2_eval_states, self.stage2_eval_lengths = self._build_stage2_eval_set()
            self.search_eval_states = self._stage2_scrambles(
                self.config.search_eval_count, SEARCH_EVAL_LENGTH, min_depth=SEARCH_EVAL_LENGTH,
                generator=search_generator,
            )
        else:
            self.search_eval_states, _ = self.engine.random_scrambles(
                self.config.search_eval_count, SEARCH_EVAL_LENGTH, min_depth=SEARCH_EVAL_LENGTH,
                generator=search_generator,
            )

    def _encode(self, states: torch.Tensor) -> torch.Tensor:
        return one_hot(self.view(states)) if self.view is not None else one_hot(states)

    def _build_eval_set(self):
        """Fixed states at each exact scramble depth, drawn from a separate RNG stream."""
        generator = torch.Generator().manual_seed(self.config.seed + 10_000)
        states, depths = [], []
        for depth in range(1, self.config.max_scramble + 1):
            s, d = self.engine.random_scrambles(
                self.config.eval_per_depth, depth, min_depth=depth, generator=generator
            )
            states.append(s)
            depths.append(d)
        return torch.cat(states), torch.cat(depths)

    def _build_stage2_eval_set(self):
        """Centers-solved cubes after each of STAGE2_EVAL_LENGTHS center-preserving steps:
        what the edges stage is handed once centers are done. Separate RNG stream."""
        generator = torch.Generator().manual_seed(self.config.seed + 20_000)
        states, lengths = [], []
        for length in STAGE2_EVAL_LENGTHS:
            states.append(self._stage2_scrambles(self.config.eval_per_depth, length,
                                                 min_depth=length, generator=generator))
            lengths.append(torch.full((self.config.eval_per_depth,), length, device=self.device))
        return torch.cat(states), torch.cat(lengths)

    @property
    def run_dir(self) -> Path:
        return Path(self.config.run_dir)

    def _build_stage2_perms(self) -> torch.Tensor:
        """Outer turns + center-preserving macros as (P, 96) long tensor on device."""
        import numpy as np
        from . import stages
        from .moves import move_table

        table = move_table(4)
        perms = np.stack(
            [table[t] for t in table.tokens if "w" not in t]
            + [stages._alg_perm(m) for m in stages.CENTER_PRESERVING_MACROS]
        )
        return torch.as_tensor(perms, dtype=torch.long, device=self.device)

    def _stage2_scrambles(self, batch: int, max_depth: int, min_depth: int = 1,
                          generator: torch.Generator | None = None) -> torch.Tensor:
        """Variable-depth scrambles preserving centers, using `self.generator` by default."""
        generator = generator or self.generator
        perms = self._stage2_perms
        depths = torch.randint(min_depth, max_depth + 1, (batch,), generator=generator)
        choices = torch.randint(0, len(perms), (max_depth, batch), generator=generator)
        depths, choices = depths.to(self.device), choices.to(self.device)

        states = self.engine.solved(batch)
        for step in range(max_depth):
            active = (depths > step).unsqueeze(1)
            next_states = states.gather(1, perms[choices[step]])
            states = torch.where(active, next_states, states)
        return states

    def _sample_training_states(self) -> torch.Tensor:
        if self._stage2_perms is None:
            states, _ = self.engine.random_scrambles(
                self.config.batch_size, self.config.max_scramble, min_depth=1, generator=self.generator
            )
            return states
        # Same split as before stage2_fraction existed when it is 0.5 (s1 gets the floor).
        half = int(self.config.batch_size * (1 - self.config.stage2_fraction))
        rest = self.config.batch_size - half
        s1, _ = self.engine.random_scrambles(
            half, self.config.max_scramble, min_depth=1, generator=self.generator
        )
        # Outer turns never split a wing pair, so this half needs far more steps than
        # max_scramble to look like a cube after the centers stage (about 20% of wings
        # paired; 25 steps leaves about 47%).
        s2 = self._stage2_scrambles(rest, self.config.stage2_max_scramble or self.config.max_scramble,
                                    min_depth=1)
        return torch.cat([s1, s2], dim=0)

    def step(self) -> tuple[torch.Tensor, torch.Tensor]:
        """One DAVI iteration. Returns (loss, mean target), both still on the device."""
        states = self._sample_training_states()
        targets = compute_targets(
            self.engine, self.target_net, states, self.config.target_chunk,
            goal=self.goal, view=self.view,
        )

        self.net.train()
        loss = F.mse_loss(self.net(self._encode(states)), targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        self.iteration += 1

        loss, mean_target = loss.detach(), targets.mean()
        self._check_sum += loss
        self._check_target_sum += mean_target
        self._check_count += 1
        return loss, mean_target

    def maybe_update_target(self) -> dict | None:
        if self.iteration % self.config.update_check_interval != 0:
            return None
        mean_loss = (self._check_sum / self._check_count).item()
        mean_target = (self._check_target_sum / self._check_count).item()
        relative_error = mean_loss ** 0.5 / max(mean_target, 1e-8)

        if self.config.update_rel_threshold is not None:
            updated = relative_error < self.config.update_rel_threshold
        else:
            updated = mean_loss < self.config.update_threshold
        if updated:
            self.target_net.load_state_dict(self.net.state_dict())
            self.target_updates += 1

        self._check_sum.zero_()
        self._check_target_sum.zero_()
        self._check_count = 0
        return {"check_loss": mean_loss, "mean_target": mean_target,
                "relative_error": relative_error, "updated": updated}

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Mean predicted cost-to-go and greedy solve rate at each scramble depth."""
        was_training = self.net.training
        self.net.eval()
        predicted = self.net(self._encode(self.eval_states))
        self.net.train(was_training)

        solved, steps = greedy_solve(
            self.engine, self.net, self.eval_states, max_steps=2 * self.config.max_scramble,
            goal=self.goal, view=self.view,
        )

        report = {"depth": [], "mean_cost_to_go": [], "greedy_solved": [], "greedy_steps": []}
        for depth in range(1, self.config.max_scramble + 1):
            mask = self.eval_depths == depth
            hit = solved[mask]
            report["depth"].append(depth)
            report["mean_cost_to_go"].append(round(predicted[mask].mean().item(), 3))
            report["greedy_solved"].append(round(hit.float().mean().item(), 3))
            report["greedy_steps"].append(
                round(steps[mask][hit].float().mean().item(), 2) if hit.any() else None
            )
        report["overall_solved"] = round(solved.float().mean().item(), 3)
        if self._stage2_perms is not None:
            report["post_centers"] = self._evaluate_post_centers()
        return report

    @torch.no_grad()
    def _evaluate_post_centers(self) -> dict:
        """Predicted cost-to-go (mean, 10th and 90th percentile) and greedy solve rate on
        centers-solved cubes by scramble length. A useful heuristic keeps rising with
        length instead of flattening while most wings are still unpaired."""
        was_training = self.net.training
        self.net.eval()
        predicted = self.net(self._encode(self.stage2_eval_states))
        self.net.train(was_training)
        solved, steps = greedy_solve(
            self.engine, self.net, self.stage2_eval_states, max_steps=STAGE2_GREEDY_STEPS,
            goal=self.goal, view=self.view,
        )
        report = {"length": [], "mean_cost_to_go": [], "p10": [], "p90": [], "greedy_solved": []}
        for length in STAGE2_EVAL_LENGTHS:
            mask = self.stage2_eval_lengths == length
            h = predicted[mask].float()
            report["length"].append(length)
            report["mean_cost_to_go"].append(round(h.mean().item(), 3))
            report["p10"].append(round(h.quantile(0.1).item(), 3))
            report["p90"].append(round(h.quantile(0.9).item(), 3))
            report["greedy_solved"].append(round(solved[mask].float().mean().item(), 3))
        return report

    def search_evaluate(self) -> dict:
        """Batch Weighted A* with the current net, as the staged solver runs it (weight
        0.6, batch 100), on cubes after SEARCH_EVAL_LENGTH random steps (stage="edges":
        center-preserving steps from solved centers)."""
        from .search import bwas, net_heuristic

        heuristic = net_heuristic(self.net, view=self.view)
        results = [
            bwas(self.engine, state, heuristic, goal=self.goal, weight=0.6, batch_size=100,
                 max_nodes=self.config.search_eval_max_nodes)
            for state in self.search_eval_states
        ]
        solved = [r for r in results if r.solved]
        return {
            "cubes": len(results),
            "solved": len(solved),
            "mean_moves": round(sum(len(r.path) for r in solved) / len(solved), 2) if solved else None,
            "mean_nodes": round(sum(r.nodes_generated for r in results) / max(len(results), 1)),
            "mean_seconds": round(sum(r.seconds for r in results) / max(len(results), 1), 2),
        }

    def train(self, iterations: int | None = None, echo=print) -> None:
        total = iterations if iterations is not None else self.config.iterations
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.json").write_text(json.dumps(asdict(self.config), indent=2))
        stage_desc = f" stage={self.config.stage}" if self.config.stage else ""
        echo(f"training N={self.config.n}{stage_desc} on {self.device} with {self.engine.num_moves} moves, "
             f"iterations {self.iteration} -> {total}")

        log_sum = torch.zeros((), device=self.device)
        log_target_sum = torch.zeros((), device=self.device)
        log_count = 0
        window_start = time.perf_counter()

        with open(self.run_dir / "log.jsonl", "a") as log:
            def write(record):
                log.write(json.dumps(record) + "\n")
                log.flush()

            while self.iteration < total:
                loss, mean_target = self.step()
                log_sum += loss
                log_target_sum += mean_target
                log_count += 1

                check = self.maybe_update_target()
                if check is not None:
                    write({"iteration": self.iteration, "target_check": check,
                           "target_updates": self.target_updates})

                if self.iteration % self.config.log_interval == 0 or self.iteration == total:
                    elapsed = time.perf_counter() - window_start
                    record = {
                        "iteration": self.iteration,
                        "loss": (log_sum / log_count).item(),
                        "mean_target": (log_target_sum / log_count).item(),
                        "lr": self.scheduler.get_last_lr()[0],
                        "target_updates": self.target_updates,
                        "states_per_sec": round(log_count * self.config.batch_size / elapsed),
                    }
                    write(record)
                    echo(f"it {record['iteration']:>6}  loss {record['loss']:.4f}  "
                         f"target updates {record['target_updates']:>3}  "
                         f"{record['states_per_sec']:>7} states/s")
                    log_sum.zero_()
                    log_target_sum.zero_()
                    log_count = 0
                    window_start = time.perf_counter()

                if self.config.eval_interval and (
                    self.iteration % self.config.eval_interval == 0 or self.iteration == total
                ):
                    report = self.evaluate()
                    write({"iteration": self.iteration, "eval": report})
                    echo(f"  eval  greedy solved {report['overall_solved']:.1%}  "
                         f"cost-to-go by depth {report['mean_cost_to_go']}")
                    if "post_centers" in report:
                        post = report["post_centers"]
                        echo(f"  post-centers  lengths {post['length']}  cost-to-go {post['mean_cost_to_go']}  "
                             f"greedy solved {post['greedy_solved']}")

                if self.config.search_eval_interval and (
                    self.iteration % self.config.search_eval_interval == 0 or self.iteration == total
                ):
                    search = self.search_evaluate()
                    write({"iteration": self.iteration, "search_eval": search})
                    echo(f"  search  solved {search['solved']}/{search['cubes']} cubes  "
                         f"mean moves {search['mean_moves']}  mean nodes {search['mean_nodes']}  "
                         f"{search['mean_seconds']} s/cube")

                if self.stop_requested:
                    self.save_checkpoint()
                    echo(f"stop requested: checkpoint saved at iteration {self.iteration}")
                    return

                if self.config.checkpoint_interval and (
                    self.iteration % self.config.checkpoint_interval == 0
                ):
                    self.save_checkpoint()

        self.save_checkpoint()

    def save_checkpoint(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path else self.run_dir / "checkpoint.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "config": asdict(self.config),
            "iteration": self.iteration,
            "target_updates": self.target_updates,
            "check_sum": self._check_sum.item(),
            "check_target_sum": self._check_target_sum.item(),
            "check_count": self._check_count,
            "net": self.net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "generator": self.generator.get_state(),
        }
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)
        return path

    RESUMABLE_OVERRIDES = frozenset(
        {
            "iterations",
            "device",
            "log_interval",
            "eval_interval",
            "search_eval_interval",
            "search_eval_count",
            "search_eval_max_nodes",
            "checkpoint_interval",
            "run_dir",
            "matmul_precision",
        }
    )

    @classmethod
    def from_checkpoint(cls, path: str | Path, **overrides) -> "DaviTrainer":
        """Resume a run. Only settings that cannot change what was learned may be overridden."""
        illegal = set(overrides) - cls.RESUMABLE_OVERRIDES
        if illegal:
            raise ValueError(f"cannot override {sorted(illegal)} when resuming; "
                             f"allowed: {sorted(cls.RESUMABLE_OVERRIDES)}")

        state = torch.load(path, map_location="cpu")
        # Fields added since the checkpoint was written fall back to their defaults,
        # which are chosen to reproduce the behaviour from before they existed.
        known = {f.name for f in fields(DaviConfig)}
        saved = {k: v for k, v in state["config"].items() if k in known}
        trainer = cls(DaviConfig(**{**saved, **overrides}))

        trainer.net.load_state_dict(state["net"])
        trainer.target_net.load_state_dict(state["target_net"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.scheduler.load_state_dict(state["scheduler"])
        trainer.generator.set_state(state["generator"])
        trainer.iteration = state["iteration"]
        trainer.target_updates = state["target_updates"]
        trainer._check_sum.fill_(state["check_sum"])
        # Checkpoints from the first 2x2 run predate this field; that run uses the
        # absolute rule, which never reads it.
        trainer._check_target_sum.fill_(state.get("check_target_sum", 0.0))
        trainer._check_count = state["check_count"]
        return trainer

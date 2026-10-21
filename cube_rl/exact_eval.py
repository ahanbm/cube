"""Score trained 2x2 cost-to-go networks against exact BFS distances.

    python -m cube_rl.exact_eval runs/2x2-first runs/2x2-rel08

For each run: prediction error by true distance, and greedy solve rates on (a) a
fixed number of states at every distance and (b) uniformly random 2x2 states,
which is the honest "solve rate on a random 2x2" number. Writes
exact_eval.json into each run directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .bfs import exact_table
from .davi import DaviTrainer, greedy_solve
from .encoding import one_hot


@torch.no_grad()
def predict(trainer: DaviTrainer, states: np.ndarray, batch: int = 8192) -> np.ndarray:
    was_training = trainer.net.training
    trainer.net.eval()
    try:
        out = []
        for start in range(0, len(states), batch):
            chunk = torch.as_tensor(states[start:start + batch], device=trainer.device)
            out.append(trainer.net(one_hot(chunk)).cpu().numpy())
        return np.concatenate(out)
    finally:
        trainer.net.train(was_training)


def _greedy(trainer: DaviTrainer, states: np.ndarray, max_steps: int):
    solved, steps = greedy_solve(
        trainer.engine, trainer.net, torch.as_tensor(states, device=trainer.device), max_steps
    )
    return solved.cpu().numpy(), steps.cpu().numpy()


def evaluate_against_table(
    trainer: DaviTrainer, per_distance: int = 200, uniform: int = 2000, seed: int = 0,
    max_steps: int = 30,
) -> dict:
    if trainer.config.n != 2:
        raise ValueError(f"exact distances exist only for the 2x2, got N={trainer.config.n}")

    table = exact_table("htm")
    rng = np.random.default_rng(seed)

    states, dists = table.sample(per_distance, rng)
    preds = predict(trainer, states)
    solved, steps = _greedy(trainer, states, max_steps)

    rows = []
    for d in range(1, table.max_distance + 1):
        m = dists == d
        err = preds[m] - d
        rows.append({
            "distance": d,
            "count": int(m.sum()),
            "mean_prediction": round(float(preds[m].mean()), 3),
            "bias": round(float(err.mean()), 3),
            "mae": round(float(np.abs(err).mean()), 3),
            "greedy_solved": round(float(solved[m].mean()), 3),
            "greedy_optimal": round(float((solved[m] & (steps[m] == d)).mean()), 3),
        })

    u_states, u_dists = table.sample_uniform(uniform, rng)
    u_preds = predict(trainer, u_states)
    u_solved, u_steps = _greedy(trainer, u_states, max_steps)
    u_err = u_preds - u_dists
    hit = u_solved.astype(bool)

    return {
        "iteration": trainer.iteration,
        "target_updates": trainer.target_updates,
        "by_distance": rows,
        "uniform_random": {
            "count": uniform,
            "mean_true_distance": round(float(u_dists.mean()), 3),
            "mean_prediction": round(float(u_preds.mean()), 3),
            "bias": round(float(u_err.mean()), 3),
            "mae": round(float(np.abs(u_err).mean()), 3),
            "greedy_solved": round(float(u_solved.mean()), 3),
            "greedy_optimal": round(float((hit & (u_steps == u_dists)).mean()), 3),
            "mean_extra_moves_when_solved": (
                round(float((u_steps[hit] - u_dists[hit]).mean()), 3) if hit.any() else None
            ),
        },
    }


def format_report(name: str, report: dict) -> str:
    lines = [f"{name}  (iteration {report['iteration']}, {report['target_updates']} target updates)",
             "  dist  count   predicted   bias    MAE   greedy solved  optimal"]
    for r in report["by_distance"]:
        lines.append(
            f"  {r['distance']:>4}  {r['count']:>5}   {r['mean_prediction']:>8.2f}  {r['bias']:>+6.2f}  "
            f"{r['mae']:>5.2f}   {r['greedy_solved']:>12.1%}  {r['greedy_optimal']:>7.1%}"
        )
    u = report["uniform_random"]
    lines.append(
        f"  uniform random 2x2 ({u['count']} states, mean true distance {u['mean_true_distance']}): "
        f"predicted {u['mean_prediction']}, bias {u['bias']:+}, MAE {u['mae']}, "
        f"greedy solved {u['greedy_solved']:.1%}, optimal {u['greedy_optimal']:.1%}"
    )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score 2x2 checkpoints against exact distances.")
    parser.add_argument("runs", nargs="+", help="run directories containing checkpoint.pt")
    parser.add_argument("--per-distance", type=int, default=200)
    parser.add_argument("--uniform", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    for run in args.runs:
        run = Path(run)
        overrides = {"device": args.device} if args.device else {}
        trainer = DaviTrainer.from_checkpoint(run / "checkpoint.pt", **overrides)
        report = evaluate_against_table(trainer, args.per_distance, args.uniform, args.seed)
        (run / "exact_eval.json").write_text(json.dumps(report, indent=2))
        print(format_report(run.name, report))
        print()


if __name__ == "__main__":
    main()

"""Evaluate a 4x4 stage-1 (centers) checkpoint on states it was not trained on.

    python -m cube_rl.eval_stage1 runs/4x4-stage1-l40/checkpoint.pt
    python -m cube_rl.eval_stage1 CKPT --count 100 --baseline

The training log's eval uses the training mix (exact scramble depths 1..K), which
flatters the network. This reports, on depth-1000 scrambles (the same test set as
cube_rl.tpr and eval_4x4's "ours" set):

  value     mean predicted cost-to-go by scramble depth, including depths past K;
            it should rise and then level off, not keep climbing or collapse
  greedy    follow the lowest predicted cost; a cheap signal check
  bwas      Batch Weighted A* to centers_solved with the network, the real use;
            solve rate, solution length, nodes and time, and h(start) / length
  baseline  (--baseline) the same search with the hand-written centers heuristic

Results go to <checkpoint dir>/eval-iter<N>.json, so successive checkpoints of one
run can be compared.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from . import stages
from .davi import DaviTrainer, greedy_solve
from .encoding import one_hot
from .search import bwas, net_heuristic
from .staged import SearchSettings, centers_heuristic
from .tpr import make_test_set

VALUE_DEPTHS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 100, 1000)


def load(path, device: str = "cpu") -> DaviTrainer:
    trainer = DaviTrainer.from_checkpoint(path, device=device)
    if trainer.config.n != 4 or trainer.config.stage != "centers":
        raise ValueError(f"not a stage-1 checkpoint: N={trainer.config.n}, stage={trainer.config.stage!r}")
    trainer.net.eval()
    return trainer


@torch.no_grad()
def value_by_depth(trainer: DaviTrainer, per_depth: int = 100, seed: int = 1) -> dict:
    """Mean and spread of predicted cost-to-go at each exact scramble depth."""
    generator = torch.Generator().manual_seed(seed)
    report = {}
    for depth in VALUE_DEPTHS:
        states, _ = trainer.engine.random_scrambles(per_depth, depth, min_depth=depth, generator=generator)
        h = trainer.net(one_hot(stages.center_view(states))).clamp_min(0)
        h = h.masked_fill(stages.centers_solved(states), 0.0)
        report[depth] = {"mean": round(h.mean().item(), 2), "std": round(h.std().item(), 2),
                         "already_solved": int(stages.centers_solved(states).sum())}
    return report


def search_all(engine, states, heuristic, settings: SearchSettings) -> list[dict]:
    records = []
    for i, state in enumerate(states):
        found = bwas(engine, state, heuristic, goal=stages.centers_solved, weight=settings.weight,
                     batch_size=settings.batch_size, max_nodes=settings.max_nodes,
                     time_limit=settings.time_limit)
        h0 = float(heuristic(state[None])[0])
        records.append({"index": i, "solved": found.solved, "moves": found.length,
                        "nodes": found.nodes_generated, "seconds": round(found.seconds, 3),
                        "h_start": round(h0, 2), "solution": " ".join(found.path) if found.solved else None})
    return records


def summarise(records: list[dict]) -> dict:
    hit = [r for r in records if r["solved"]]
    lengths = [r["moves"] for r in hit]
    mean = lambda xs: round(statistics.mean(xs), 2) if xs else None
    return {
        "cubes": len(records),
        "solved": len(hit),
        "mean_moves": mean(lengths),
        "median_moves": statistics.median(lengths) if lengths else None,
        "max_moves": max(lengths) if lengths else None,
        "mean_nodes": mean([r["nodes"] for r in records]),
        "mean_seconds": mean([r["seconds"] for r in records]),
        # Below 1 the network underestimates the remaining cost; DAVI nets usually do.
        "mean_h_over_length": mean([r["h_start"] / r["moves"] for r in hit if r["moves"]]),
    }


def evaluate(path, count=100, depth=1000, seed=0, settings=SearchSettings(time_limit=30.0),
             device="cpu", baseline=False, echo=print) -> dict:
    trainer = load(path, device)
    engine = trainer.engine
    states = torch.as_tensor(make_test_set(count, depth, seed), device=engine.device)
    out = {"checkpoint": str(path), "iteration": trainer.iteration,
           "target_updates": trainer.target_updates, "max_scramble": trainer.config.max_scramble,
           "test_set": {"count": count, "depth": depth, "seed": seed},
           "settings": vars(settings)}

    out["value_by_depth"] = value_by_depth(trainer)
    echo(f"iteration {trainer.iteration}, {trainer.target_updates} target updates, "
         f"trained on depths 1..{trainer.config.max_scramble}")
    echo("depth  " + " ".join(f"{d:>6}" for d in VALUE_DEPTHS))
    echo("h      " + " ".join(f"{v['mean']:>6.2f}" for v in out["value_by_depth"].values()))

    solved, steps = greedy_solve(engine, trainer.net, states, max_steps=100,
                                 goal=stages.centers_solved, view=stages.center_view)
    hit = steps[solved].float()
    out["greedy"] = {"solved": int(solved.sum()), "cubes": count,
                     "mean_steps": round(hit.mean().item(), 2) if solved.any() else None}
    echo(f"greedy   {out['greedy']['solved']}/{count} solved, mean {out['greedy']['mean_steps']} moves")

    runs = [("bwas", net_heuristic(trainer.net, view=stages.center_view))]
    if baseline:
        runs.append(("baseline", centers_heuristic(engine)))
    for name, heuristic in runs:
        records = search_all(engine, states, heuristic, settings)
        out[name] = {"summary": summarise(records), "records": records}
        s = out[name]["summary"]
        echo(f"{name:<8} {s['solved']}/{count} solved, mean {s['mean_moves']} moves "
             f"(median {s['median_moves']}, max {s['max_moves']}), {s['mean_nodes']:.0f} nodes, "
             f"{s['mean_seconds']} s/cube, h/length {s['mean_h_over_length']}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a 4x4 stage-1 (centers) checkpoint.")
    parser.add_argument("checkpoint")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--depth", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weight", type=float, default=SearchSettings.weight)
    parser.add_argument("--batch-size", type=int, default=SearchSettings.batch_size)
    parser.add_argument("--max-nodes", type=int, default=SearchSettings.max_nodes)
    parser.add_argument("--time-limit", type=float, default=30.0)
    parser.add_argument("--baseline", action="store_true", help="also search with the hand-written heuristic")
    parser.add_argument("--json", help="default: <checkpoint dir>/eval-iter<N>.json")
    args = parser.parse_args(argv)

    settings = SearchSettings(args.weight, args.batch_size, args.max_nodes, args.time_limit)
    out = evaluate(args.checkpoint, args.count, args.depth, args.seed, settings, args.device, args.baseline)
    path = Path(args.json or Path(args.checkpoint).parent / f"eval-iter{out['iteration']}.json")
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

"""Run the staged 4x4 solver on the shared depth-1000 test set.

    python -m cube_rl.eval_staged --centers-checkpoint runs/4x4-stage1-l40/checkpoint.pt \\
        --edges-checkpoint runs/4x4-stage2-l40/checkpoint.pt \\
        --finish-checkpoint runs/3x3-l40-120k/checkpoint.pt --max-nodes 2000000

Uses the same 100 states as cube_rl.tpr and eval_4x4's "ours" set, so the totals
compare directly with TPR. Reports where unsolved cubes fail, and moves and time
per stage for solved ones. Stages without a checkpoint use staged.py's
hand-written heuristics.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

from .staged import SearchSettings, StagedSolver
from .tpr import make_test_set

STAGES = ("centers", "edges", "parity", "finish")


def run(solver: StagedSolver, states, echo=print) -> list[dict]:
    records = []
    for i, state in enumerate(states):
        result = solver.solve(state)
        records.append({
            "index": i, "solved": result.solved, "failed_stage": result.failed_stage,
            "moves": len(result.path),
            "stages": {s.name: {"solved": s.solved, "moves": len(s.path), "nodes": s.nodes,
                                "seconds": round(s.seconds, 3)} for s in result.stages},
            "solution": " ".join(result.path) if result.solved else None,
        })
        parts = "  ".join(f"{s.name} {len(s.path)}mv/{s.seconds:.1f}s" + ("" if s.solved else " FAILED")
                          for s in result.stages)
        echo(f"cube {i}: {'solved' if result.solved else 'unsolved'} in {len(result.path)} moves | {parts}")
    return records


def summarise(records: list[dict]) -> dict:
    mean = lambda xs: round(statistics.mean(xs), 2) if xs else None
    solved = [r for r in records if r["solved"]]
    reached = {name: [r["stages"][name] for r in records if name in r["stages"]] for name in STAGES}
    return {
        "cubes": len(records),
        "solved": len(solved),
        "failed_at": dict(collections.Counter(r["failed_stage"] for r in records if not r["solved"])),
        "mean_moves": mean([r["moves"] for r in solved]),
        "mean_seconds": mean([sum(s["seconds"] for s in r["stages"].values()) for r in solved]),
        "per_stage": {
            name: {"reached": len(runs), "solved": sum(s["solved"] for s in runs),
                   "mean_moves": mean([s["moves"] for s in runs if s["solved"]]),
                   "mean_seconds": mean([s["seconds"] for s in runs])}
            for name, runs in reached.items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the staged 4x4 solver on the shared test set.")
    parser.add_argument("--centers-checkpoint")
    parser.add_argument("--edges-checkpoint")
    parser.add_argument("--finish-checkpoint")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--depth", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weight", type=float, default=SearchSettings.weight)
    parser.add_argument("--batch-size", type=int, default=SearchSettings.batch_size)
    parser.add_argument("--max-nodes", type=int, default=SearchSettings.max_nodes)
    parser.add_argument("--time-limit", type=float, default=SearchSettings.time_limit)
    parser.add_argument("--json", help="write per-cube records and the summary to this path")
    args = parser.parse_args(argv)

    settings = SearchSettings(args.weight, args.batch_size, args.max_nodes, args.time_limit)
    solver = StagedSolver.from_checkpoints(centers=args.centers_checkpoint, edges=args.edges_checkpoint,
                                           finish=args.finish_checkpoint, device=args.device,
                                           settings=settings)
    records = run(solver, make_test_set(args.count, args.depth, args.seed))
    summary = summarise(records)
    print(json.dumps(summary, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps({"args": vars(args), "summary": summary, "records": records},
                                              indent=2))


if __name__ == "__main__":
    main()

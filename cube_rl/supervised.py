"""Supervised capacity check: fit the cost-to-go network to exact 2x2 distances.

Same network, optimizer and gradient-step budget as a DAVI run, but the targets
are true distances from the BFS table instead of bootstrapped Bellman targets.
Each training state gets a random whole-cube rotation, because the DAVI networks
see the cube in every orientation and must represent the same function.

If this network can fit distances 8-11, the DAVI networks' ceiling comes from
DAVI's training dynamics rather than the network's capacity.

    python -m cube_rl.supervised --run-dir runs/2x2-supervised
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .bfs import ExactTable, decode, exact_table, rotations
from .davi import DaviConfig, DaviTrainer
from .encoding import one_hot
from .exact_eval import evaluate_against_table, format_report


def sample_batch(table: ExactTable, batch: int, rng: np.random.Generator):
    """Uniformly random states, each in a random orientation, with exact distances."""
    index = rng.integers(len(table.keys), size=batch)
    states = decode(table.keys[index])
    turns = rotations()[rng.integers(len(rotations()), size=batch)]
    return np.take_along_axis(states, turns, axis=1), table.dists[index].astype(np.float32)


def train_supervised(trainer: DaviTrainer, iterations: int, seed: int = 0,
                     log_interval: int = 500, echo=print) -> list[dict]:
    """Regress `trainer.net` onto exact distances, reusing its optimizer and LR schedule."""
    table = exact_table("htm")
    rng = np.random.default_rng(seed)
    batch = trainer.config.batch_size
    log = []

    trainer.net.train()
    window = torch.zeros((), device=trainer.device)
    count, start = 0, time.perf_counter()
    while trainer.iteration < iterations:
        states, dists = sample_batch(table, batch, rng)
        predicted = trainer.net(one_hot(torch.as_tensor(states, device=trainer.device)))
        loss = F.mse_loss(predicted, torch.as_tensor(dists, device=trainer.device))

        trainer.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        trainer.optimizer.step()
        trainer.scheduler.step()
        trainer.iteration += 1
        window += loss.detach()
        count += 1

        if trainer.iteration % log_interval == 0 or trainer.iteration == iterations:
            record = {
                "iteration": trainer.iteration,
                "loss": (window / count).item(),
                "states_per_sec": round(count * batch / (time.perf_counter() - start)),
            }
            log.append(record)
            echo(f"it {record['iteration']:>6}  loss {record['loss']:.4f}  "
                 f"{record['states_per_sec']:>7} states/s")
            window.zero_()
            count, start = 0, time.perf_counter()

    # A DAVI checkpoint carries a target net; keep it equal so the file is self-consistent.
    trainer.target_net.load_state_dict(trainer.net.state_dict())
    return log


def main(argv=None):
    defaults = DaviConfig()
    parser = argparse.ArgumentParser(description="Fit the cost-to-go net to exact 2x2 distances.")
    parser.add_argument("--run-dir", default="runs/2x2-supervised")
    parser.add_argument("--iterations", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--hidden1", type=int, default=defaults.hidden1)
    parser.add_argument("--hidden2", type=int, default=defaults.hidden2)
    parser.add_argument("--num-blocks", type=int, default=defaults.num_blocks)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    config = DaviConfig(
        n=2, device=args.device, seed=args.seed, batch_size=args.batch_size,
        iterations=args.iterations, hidden1=args.hidden1, hidden2=args.hidden2,
        num_blocks=args.num_blocks, eval_interval=0, eval_per_depth=1,
        checkpoint_interval=0, run_dir=args.run_dir,
    )
    trainer = DaviTrainer(config)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"supervised fit to exact distances on {trainer.device}, {args.iterations} iterations")

    log = train_supervised(trainer, args.iterations, seed=args.seed)
    trainer.save_checkpoint()

    report = evaluate_against_table(trainer)
    (run_dir / "exact_eval.json").write_text(json.dumps(report, indent=2))
    (run_dir / "supervised.json").write_text(json.dumps({
        "method": "supervised regression onto exact BFS distances, random whole-cube rotation per state",
        "config": asdict(config),
        "log": log,
    }, indent=2))
    print()
    print(format_report(run_dir.name, report))


if __name__ == "__main__":
    main()

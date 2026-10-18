"""Throughput benchmark for the batched engine's DAVI hot path.

    python -m cube_rl.bench                 # every available device
    python -m cube_rl.bench --device mps --json bench.json

Times `expand` plus the goal check on its output, which is what DAVI runs once
per training iteration before the network sees anything.
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import torch

from .engine import CubeEngine


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def time_expand(engine: CubeEngine, batch: int, repeats: int) -> float:
    """Successor states produced (and goal-checked) per second."""
    states, _ = engine.random_scrambles(
        batch, 30, generator=torch.Generator().manual_seed(0)
    )
    for _ in range(3):
        engine.is_goal(engine.expand(states))
    _sync(engine.device)

    start = time.perf_counter()
    for _ in range(repeats):
        engine.is_goal(engine.expand(states))
    _sync(engine.device)
    elapsed = time.perf_counter() - start
    return batch * engine.num_moves * repeats / elapsed


def run(devices, sizes, batches, repeats):
    rows = []
    for device in devices:
        for n in sizes:
            engine = CubeEngine(n, device=device)
            for batch in batches:
                rate = time_expand(engine, batch, repeats)
                rows.append(
                    {"device": device, "n": n, "moves": engine.num_moves,
                     "batch": batch, "successors_per_sec": rate}
                )
                print(f"{device:>4}  N={n}  M={engine.num_moves:<2}  batch={batch:>6}  "
                      f"{rate / 1e6:8.1f} M successors/s", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", action="append", help="repeatable; default: all available")
    parser.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--batches", type=int, nargs="+", default=[1_000, 10_000, 50_000])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--json", help="also write results to this path")
    args = parser.parse_args(argv)

    rows = run(args.device or available_devices(), args.sizes, args.batches, args.repeats)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(
                {"machine": platform.platform(), "processor": platform.processor(),
                 "torch": torch.__version__, "results": rows},
                f, indent=2,
            )


if __name__ == "__main__":
    main()

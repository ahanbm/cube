"""Train a cost-to-go network with DAVI.

    python -m cube_rl.train --n 2 --iterations 5000 --run-dir runs/2x2
    python -m cube_rl.train --resume runs/2x2 --iterations 10000

On SIGTERM it checkpoints after the current iteration and exits with status 143.

Writes config.json, log.jsonl and checkpoint.pt into the run directory.
"""

from __future__ import annotations

import argparse
import signal
import sys
from dataclasses import fields
from pathlib import Path

from .davi import DaviConfig, DaviTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resume", metavar="RUN_DIR", help="continue from RUN_DIR/checkpoint.pt")
    for f in fields(DaviConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.name == "tokens":
            parser.add_argument(flag, nargs="+", default=argparse.SUPPRESS,
                                help="move tokens to train with (default: full move set)")
        elif f.default is None:
            parser.add_argument(flag, type=f.metadata.get("type", str), default=argparse.SUPPRESS)
        else:
            parser.add_argument(flag, type=type(f.default), default=argparse.SUPPRESS,
                                help=f"default: {f.default}")
    return parser


def main(argv=None):
    args = vars(build_parser().parse_args(argv))
    resume = args.pop("resume", None)

    if resume:
        trainer = DaviTrainer.from_checkpoint(Path(resume) / "checkpoint.pt", **args)
    else:
        trainer = DaviTrainer(DaviConfig(**args))

    # Slurm sends SIGTERM on preemption and at the time limit: finish the current
    # iteration, checkpoint, and exit 143 so a requeued job resumes from there.
    # (Periodic checkpoints still matter: with GraceTime=0 SIGKILL may follow at once.)
    signal.signal(signal.SIGTERM, lambda *_: setattr(trainer, "stop_requested", True))
    trainer.train()
    if trainer.stop_requested:
        sys.exit(143)


if __name__ == "__main__":
    main()

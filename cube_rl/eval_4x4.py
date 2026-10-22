"""Run a 4x4 solver on a fixed test set and re-check every solution in our engine.

    python -m cube_rl.eval_4x4 make-test-set
    python -m cube_rl.eval_4x4 run --test-set santa --beam 262144 --limit 20

Test sets, stored in cube_rl/cayley_data/ in CayleyPy's state format so its
test.py can read them unchanged:

    santa  the 43 Kaggle Santa 2023 scrambles the CayleyPy paper reports on
    rnd    CayleyPy's own 100 random-walk states
    ours   100 states, each 1000 uniformly random moves of our 36-move set, seed 0

The only solver so far is CayleyPy's pretrained beam search, run through its own
test.py in its own venv (scripts/cayleypy/setup.sh). Another solver only has to
return a move list per cube: `evaluate` replays each one in our engine and counts
it in both metrics, UQTM (CayleyPy's: an inner slice is 1, a half turn 2) and
ours (outer and wide turns, a half turn 1).

CayleyPy searches for one fixed target state, while our solvers accept any
orientation, so a cube counts as solved when every face is one colour;
`solved_fixed` records whether it also reached CayleyPy's exact target.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np

from .cayley import (
    DATA_DIR,
    N,
    LayerTurn,
    cayley_moves,
    cayley_turn,
    layer_permutation,
    load_states,
    our_length,
    to_cayley_names,
    to_our_tokens,
    to_ours,
    to_theirs,
    uqtm_length,
)
from .coords import solved_state
from .moves import apply_sequence, move_table, standard_tokens

REPO = Path(__file__).resolve().parent.parent
CAYLEY_DIR = REPO / "third_party" / "cayleypy-cube"
TEST_SETS = ("santa", "rnd", "ours")
OUR_TEST_SET = {"count": 100, "depth": 1000, "seed": 0}


# --- test sets --------------------------------------------------------------------


def test_set_path(name: str) -> Path:
    if name not in TEST_SETS:
        raise ValueError(f"unknown test set {name!r}; expected one of {TEST_SETS}")
    return DATA_DIR / f"p002-t000-{name}.pt"


def load_test_set(name: str) -> np.ndarray:
    """A test set as our states, (B, 96)."""
    test_set_path(name)
    return to_ours(load_states(f"p002-t000-{name}"))


def make_our_test_set(count: int, depth: int, seed: int) -> np.ndarray:
    """Our states (count, 96), each `depth` uniformly random moves from solved."""
    table, tokens = move_table(N), standard_tokens(N)
    rng = np.random.default_rng(seed)
    return np.stack([apply_sequence(solved_state(N), rng.choice(tokens, depth), table) for _ in range(count)])


def write_our_test_set() -> Path:
    import torch

    path = test_set_path("ours")
    torch.save(torch.from_numpy(to_theirs(make_our_test_set(**OUR_TEST_SET))), path)
    return path


# --- checking solutions -----------------------------------------------------------


_layer_permutation = lru_cache(maxsize=None)(layer_permutation)


def solved_any_orientation(state: np.ndarray) -> bool:
    faces = state.reshape(6, N * N)
    return bool((faces == faces[:, :1]).all())


def check(state: np.ndarray, turns: list[LayerTurn] | None, seconds: float) -> dict:
    """Replay one solution in our engine; lengths are counted after cancelling moves."""
    record = {"found": turns is not None, "solved": False, "solved_fixed": False,
              "uqtm": None, "our_moves": None, "seconds": seconds, "solution": None,
              "cayley_solution": None}
    if turns is None:
        return record
    for turn in turns:
        state = state[_layer_permutation(turn)]
    record.update(
        solved=solved_any_orientation(state),
        solved_fixed=bool(np.array_equal(state, solved_state(N))),
        uqtm=uqtm_length(turns),
        our_moves=our_length(turns),
        solution=" ".join(to_our_tokens(turns)),
        cayley_solution=" ".join(to_cayley_names(turns)),
    )
    return record


def evaluate(states: np.ndarray, solutions, seconds) -> list[dict]:
    """Check each solver solution (a list of layer turns, or None) against its state."""
    return [{"index": i, **check(state, turns, s)}
            for i, (state, turns, s) in enumerate(zip(states, solutions, seconds))]


def summarise(records: list[dict]) -> dict:
    solved = [r for r in records if r["solved"]]
    times = [r["seconds"] for r in records]

    def mean(key):
        return round(statistics.mean(r[key] for r in solved), 2) if solved else None

    return {
        "cubes": len(records),
        "solved": len(solved),
        "solve_rate": round(len(solved) / len(records), 4) if records else None,
        "solved_fixed": sum(r["solved_fixed"] for r in records),
        "found_but_not_solved": sum(r["found"] and not r["solved"] for r in records),
        "mean_uqtm": mean("uqtm"),
        "mean_our_moves": mean("our_moves"),
        "mean_seconds": round(statistics.mean(times), 2) if times else None,
        "median_seconds": round(statistics.median(times), 2) if times else None,
    }


# --- CayleyPy ---------------------------------------------------------------------


def run_cayleypy(test_set: str, limit: int, beam: int, num_steps: int, num_attempts: int,
                 device_id: int, cpu: bool, model_id: int, epoch: int,
                 cayley_dir: Path = CAYLEY_DIR) -> tuple[list, list, dict]:
    """Run CayleyPy's test.py on the first `limit` cubes of a test set.

    The test set is copied in under a fresh dataset name, so that runs sharing a
    beam width never write the same log file; both copies are removed afterwards.
    """
    python = cayley_dir / ".venv" / "bin" / "python"
    if not python.exists():
        raise FileNotFoundError(f"{python} not found; run scripts/cayleypy/setup.sh first")
    env = dict(os.environ, **({"CUDA_VISIBLE_DEVICES": ""} if cpu else {}))

    alias = f"eval-{test_set}-{uuid.uuid4().hex[:8]}"
    dataset = cayley_dir / "datasets" / f"p002-t000-{alias}.pt"
    log = cayley_dir / "logs" / f"test_p002-t000-{alias}_{model_id}_{epoch}_B{beam}.json"
    shutil.copyfile(test_set_path(test_set), dataset)
    try:
        subprocess.run(
            [str(python), "test.py", "--group_id", "2", "--target_id", "0", "--dataset", alias,
             "--model_id", str(model_id), "--epoch", str(epoch), "--B", str(beam),
             "--num_steps", str(num_steps), "--num_attempts", str(num_attempts),
             "--tests_num", str(limit), "--device_id", str(device_id)],
            cwd=cayley_dir, env=env, check=True,
        )
        entries = json.loads(log.read_text())
    finally:
        dataset.unlink(missing_ok=True)
        log.unlink(missing_ok=True)

    names, _ = cayley_moves()
    solutions = [None if e["moves"] is None else [cayley_turn(names[m]) for m in e["moves"]]
                 for e in entries]
    seconds = [e["time"] for e in entries]

    probe = ("import sys, torch; d = int(sys.argv[1]); print(torch.__version__); "
             "print(torch.cuda.get_device_name(d) if torch.cuda.is_available() else 'cpu')")
    torch_version, device = subprocess.run(
        [str(python), "-c", probe, str(device_id)], env=env, check=True, capture_output=True, text=True,
    ).stdout.split("\n")[:2]
    commit = subprocess.run(["git", "-C", str(cayley_dir), "rev-parse", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    meta = {
        "solver": "cayleypy",
        "config": {"model_id": model_id, "epoch": epoch, "beam": beam, "num_steps": num_steps,
                   "num_attempts": num_attempts, "cayleypy_commit": commit},
        "hardware": {"device": device, "torch": torch_version, "host": socket.gethostname(),
                     "slurm_job": os.environ.get("SLURM_JOB_ID")},
    }
    return solutions, seconds, meta


# --- command line -----------------------------------------------------------------


def run(args) -> dict:
    states = load_test_set(args.test_set)[: args.limit]
    start = time.time()
    solutions, seconds, meta = run_cayleypy(
        args.test_set, len(states), args.beam, args.num_steps, args.num_attempts,
        args.device_id, args.cpu, args.model_id, args.epoch,
    )
    records = evaluate(states[: len(solutions)], solutions, seconds)
    return {
        **meta,
        "test_set": args.test_set,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start)),
        "wall_seconds": round(time.time() - start, 1),
        "summary": summarise(records),
        "cubes": records,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("make-test-set", help=f"(re)write the 'ours' test set, {OUR_TEST_SET}")

    p = commands.add_parser("run", help="run CayleyPy on a test set and check its solutions")
    p.add_argument("--test-set", choices=TEST_SETS, default="santa")
    p.add_argument("--limit", type=int, help="only the first LIMIT cubes")
    p.add_argument("--beam", type=int, default=2**18)
    p.add_argument("--num-steps", type=int, default=150)
    p.add_argument("--num-attempts", type=int, default=2)
    p.add_argument("--model-id", type=int, default=444)
    p.add_argument("--epoch", type=int, default=8192)
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--cpu", action="store_true", help="hide the GPUs from CayleyPy")
    p.add_argument("--out", type=Path, help="report path (default: runs/eval_4x4/<name>.json)")
    args = parser.parse_args(argv)

    if args.command == "make-test-set":
        print(f"wrote {write_our_test_set()}")
        return

    report = run(args)
    job = f"-{report['hardware']['slurm_job']}" if report["hardware"]["slurm_job"] else ""
    out = args.out or (REPO / "runs" / "eval_4x4" /
                       f"cayleypy-{args.model_id}-{args.test_set}-B{args.beam}-"
                       f"{time.strftime('%Y%m%d-%H%M%S')}{job}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    s = report["summary"]
    print(f"{report['solver']} {args.model_id} | {args.test_set} | beam {args.beam} | {report['hardware']['device']}")
    print(f"solved {s['solved']}/{s['cubes']} (fixed target {s['solved_fixed']}), "
          f"mean UQTM {s['mean_uqtm']}, mean ours {s['mean_our_moves']}, "
          f"{s['mean_seconds']} s per cube")
    if s["found_but_not_solved"]:
        print(f"WARNING: {s['found_but_not_solved']} solutions do not solve their cube in our engine")
    print(f"report: {out}")
    sys.exit(1 if s["found_but_not_solved"] else 0)


if __name__ == "__main__":
    main()

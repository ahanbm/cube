"""Run a 4x4 solver on a fixed test set and re-check every solution in our engine.

    python -m cube_rl.eval_4x4 make-test-set
    python -m cube_rl.eval_4x4 run --test-set santa --beam 262144 --limit 20
    python -m cube_rl.eval_4x4 run-naive --test-set all
    python -m cube_rl.eval_4x4 score --solver staged --test-set ours --limit 50 --solutions sols.json
    python -m cube_rl.eval_4x4 summary            # one table (and chart) of every report

Test sets, stored in cube_rl/cayley_data/ in CayleyPy's state format so its
test.py can read them unchanged:

    santa  the 43 Kaggle Santa 2023 scrambles the CayleyPy paper reports on
    rnd    CayleyPy's own 100 random-walk states
    ours   100 states, each 1000 uniformly random moves of our 36-move set, seed 0

`run` drives CayleyPy's beam search through its own test.py in its own venv
(scripts/cayleypy/setup.sh). Any other solver only has to return a move list per
cube, in our notation: `score` (or the `score` command) replays each one in our
engine and writes the same report. Lengths are counted in both metrics, UQTM
(CayleyPy's: an inner slice is 1, a half turn 2) and ours (outer and wide turns,
a half turn 1). `summary` collects every report into one table.

CayleyPy searches for one fixed target state, while our solvers accept any
orientation, so a cube counts as solved when every face is one colour;
`solved_fixed` records whether it also reached CayleyPy's exact target.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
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
    our_turns,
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

    def fmt_seconds(value: float) -> float:
        return round(value, 4) if value < 0.1 else round(value, 2)

    return {
        "cubes": len(records),
        "solved": len(solved),
        "solve_rate": round(len(solved) / len(records), 4) if records else None,
        "solved_fixed": sum(r["solved_fixed"] for r in records),
        "found_but_not_solved": sum(r["found"] and not r["solved"] for r in records),
        "mean_uqtm": mean("uqtm"),
        "mean_our_moves": mean("our_moves"),
        "mean_seconds": fmt_seconds(statistics.mean(times)) if times else None,
        "median_seconds": fmt_seconds(statistics.median(times)) if times else None,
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


# --- other solvers ---------------------------------------------------------------


def _machine() -> dict:
    """Where a CPU solver ran: its timings only compare with runs on the same CPU."""
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        names = [line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                 if line.startswith("model name")]
        cpu = names[0] if names else cpu
    return {"device": cpu, "host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID")}


def score(test_set: str, solutions, seconds, solver: str, limit: int | None = None,
          config: dict | None = None, hardware: dict | None = None) -> dict:
    """A report for any solver's solutions, in the same format as CayleyPy's runs.

    `solutions` holds one entry per cube of the test set (its first `limit` cubes):
    a move string in our notation, e.g. "R Uw2 F'", or None when the solver found
    nothing. Each one is replayed in our engine, as CayleyPy's are.
    """
    states = load_test_set(test_set)[:limit]
    if len(solutions) != len(states) or len(seconds) != len(states):
        raise ValueError(f"{test_set} has {len(states)} cubes here; got {len(solutions)} "
                         f"solutions and {len(seconds)} times")
    turns = [None if s is None else our_turns(s.split() if isinstance(s, str) else s) for s in solutions]
    records = evaluate(states, turns, seconds)
    return {
        "solver": solver,
        "config": config or {},
        "hardware": hardware or _machine(),
        "test_set": test_set,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary": summarise(records),
        "cubes": records,
    }


def write_report(report: dict, label: str, out: Path | None = None) -> Path:
    job = report["hardware"].get("slurm_job")
    out = out or (REPO / "runs" / "eval_4x4" /
                  f"{report['solver']}-{label}-{report['test_set']}-"
                  f"{time.strftime('%Y%m%d-%H%M%S')}{f'-{job}' if job else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    return out


def print_summary(report: dict, out: Path) -> int:
    """Print a report's headline numbers; non-zero if any found solution failed to solve."""
    s = report["summary"]
    print(f"{report['solver']} | {report['test_set']} | {report['config']} | {report['hardware']['device']}")
    print(f"solved {s['solved']}/{s['cubes']} (fixed target {s['solved_fixed']}), "
          f"mean UQTM {s['mean_uqtm']}, mean ours {s['mean_our_moves']}, "
          f"{s['mean_seconds']} s per cube")
    if s["found_but_not_solved"]:
        print(f"WARNING: {s['found_but_not_solved']} solutions do not solve their cube in our engine")
    print(f"report: {out}")
    return 1 if s["found_but_not_solved"] else 0


# --- results table ----------------------------------------------------------------

SUMMARY_COLUMNS = ("solver", "model", "test_set", "cubes", "beam", "solved", "solve_rate",
                   "mean_uqtm", "mean_our_moves", "mean_seconds", "median_seconds", "device", "report")


def collect(paths) -> list[dict]:
    """One row per report, sorted by solver, model, test set and beam width."""
    rows = []
    for path in paths:
        report = json.loads(Path(path).read_text())
        config, s = report.get("config", {}), report["summary"]
        model = (f"{config['model_id']}/e{config['epoch']}" if "model_id" in config
                 else config.get("model", ""))
        rows.append({
            "solver": report["solver"], "model": model, "test_set": report["test_set"],
            "cubes": s["cubes"], "beam": config.get("beam", ""), "solved": s["solved"],
            "solve_rate": s["solve_rate"], "mean_uqtm": s["mean_uqtm"],
            "mean_our_moves": s["mean_our_moves"], "mean_seconds": s["mean_seconds"],
            "median_seconds": s["median_seconds"], "device": report["hardware"]["device"],
            "report": Path(path).name,
        })
    return sorted(rows, key=lambda r: (r["solver"], str(r["model"]), r["test_set"], r["cubes"],
                                       r["beam"] if r["beam"] != "" else -1))


def write_summary(rows: list[dict], out_dir: Path) -> list[Path]:
    """summary.csv and summary.md, plus summary.png (length vs time) if matplotlib is installed."""
    import csv

    out_dir.mkdir(parents=True, exist_ok=True)
    written = [out_dir / "summary.csv", out_dir / "summary.md"]
    with open(written[0], "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(SUMMARY_COLUMNS[:-1]) + " |", "|" + "---|" * (len(SUMMARY_COLUMNS) - 1)]
    lines += ["| " + " | ".join(str(r[c]) for c in SUMMARY_COLUMNS[:-1]) + " |" for r in rows]
    written[1].write_text("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return written
    test_sets = sorted({r["test_set"] for r in rows})
    fig, axes = plt.subplots(1, len(test_sets), figsize=(6 * len(test_sets), 4.5), squeeze=False)
    for ax, test_set in zip(axes[0], test_sets):
        series = {}
        for r in rows:
            if r["test_set"] == test_set and r["mean_uqtm"] is not None:
                series.setdefault(f"{r['solver']} {r['model']}".strip(), []).append(r)
        for name, points in series.items():
            points.sort(key=lambda r: r["mean_seconds"])
            ax.plot([p["mean_seconds"] for p in points], [p["mean_uqtm"] for p in points], marker="o", label=name)
            for p in points:
                if p["beam"] != "":
                    ax.annotate(f"2^{int(p['beam']).bit_length() - 1}", (p["mean_seconds"], p["mean_uqtm"]),
                                textcoords="offset points", xytext=(4, 4), fontsize=8)
        ax.set_xscale("log")
        ax.set(title=f"{test_set} test set", xlabel="mean seconds per cube (log)",
               ylabel="mean solution length (UQTM)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "summary.png", dpi=150)
    written.append(out_dir / "summary.png")
    return written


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

    p = commands.add_parser("run-naive", help="run the naive beginner 4x4 reduction solver on a test set")
    p.add_argument("--test-set", choices=(*TEST_SETS, "all"), default="all")
    p.add_argument("--limit", type=int, help="only the first LIMIT cubes")
    p.add_argument("--out", type=Path, help="report path (only valid for a single test set)")

    p = commands.add_parser("score", help="check another solver's solutions and write a report")
    p.add_argument("--solver", required=True, help="name for the report, e.g. staged, unstaged, tpr")
    p.add_argument("--test-set", choices=TEST_SETS, required=True)
    p.add_argument("--limit", type=int, help="the solutions cover only the first LIMIT cubes")
    p.add_argument("--solutions", type=Path, required=True,
                   help='JSON list, one per cube: {"moves": "R Uw2 ..." or null, "seconds": 1.2}')
    p.add_argument("--config", default="{}", help="JSON object of solver settings to record")
    p.add_argument("--device", help="where the solver ran, e.g. 'RTX 3090' (default: this machine)")
    p.add_argument("--out", type=Path)

    p = commands.add_parser("summary", help="one table (and chart) of every report")
    p.add_argument("reports", nargs="*", type=Path, help="default: runs/eval_4x4/*.json")
    p.add_argument("--out-dir", type=Path, default=REPO / "runs" / "eval_4x4" / "summary")
    args = parser.parse_args(argv)

    if args.command == "make-test-set":
        print(f"wrote {write_our_test_set()}")
    elif args.command == "run":
        report = run(args)
        sys.exit(print_summary(report, write_report(report, f"{args.model_id}-B{args.beam}", args.out)))
    elif args.command == "run-naive":
        from . import naive_4x4

        sets = TEST_SETS if args.test_set == "all" else (args.test_set,)
        exit_code = 0
        for name in sets:
            report = naive_4x4.run_on_test_set(name, args.limit)
            out = write_report(report, "beginner", args.out if len(sets) == 1 else None)
            exit_code |= print_summary(report, out)
        sys.exit(exit_code)
    elif args.command == "score":
        entries = json.loads(args.solutions.read_text())
        hardware = {**_machine(), "device": args.device} if args.device else None
        report = score(args.test_set, [e["moves"] for e in entries], [e["seconds"] for e in entries],
                       args.solver, args.limit, json.loads(args.config), hardware)
        sys.exit(print_summary(report, write_report(report, "score", args.out)))
    else:
        rows = collect(args.reports or sorted((REPO / "runs" / "eval_4x4").glob("*.json")))
        if not rows:
            sys.exit("no reports found")
        written = write_summary(rows, args.out_dir)
        print(written[1].read_text())
        print("written:", ", ".join(str(path) for path in written))


if __name__ == "__main__":
    main()

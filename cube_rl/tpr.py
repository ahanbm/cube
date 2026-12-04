"""Classical 4x4 baseline: Chen Shuang's TPR solver.

TPR ("three-phase reduction", github.com/cs0x7f/TPR-4x4x4-Solver) reduces the
4x4 in phases with precomputed lookup tables, then finishes the 3x3 with
min2phase. It is the same staged structure as staged.py, with hand-engineered
search in place of learned heuristics.

Build it first (needs a JDK):    scripts/tpr/setup.sh
Then:                             python -m cube_rl.tpr --count 100 --depth 1000

TPR's 96-character input uses our per-face sticker layout exactly, with faces in
URFDLB order and colours written as face letters. Its output uses only outer and
wide turns, which are our notation as-is. Every solution is replayed in our
engine, so a format mistake shows up as "unsolved", never as a wrong result.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

from .coords import FACE_IDS, FACE_ORDER, solved_state
from .moves import apply_sequence, move_table, standard_tokens
from .notation import parse_token

N = 4
REPO = Path(__file__).resolve().parent.parent
TPR_DIR = REPO / "third_party" / "TPR-4x4x4-Solver"
TPR_FACE_ORDER = "URFDLB"


def tpr_to_ours() -> np.ndarray:
    """For each of TPR's 96 facelet positions, the matching sticker index in ours."""
    return np.array([FACE_IDS[TPR_FACE_ORDER[k // 16]] * 16 + k % 16 for k in range(96)])


def to_tpr(state: np.ndarray) -> str:
    """Our (96,) colour state as TPR's facelet string."""
    return "".join(FACE_ORDER[c] for c in np.asarray(state)[tpr_to_ours()])


def parse_tpr(solution: str) -> list[str]:
    """TPR move text, e.g. "U  Rw2 F' ", as our tokens."""
    # Whole-cube rotations (x, y, z) only reorient a solved cube, and every check
    # here accepts any orientation, so they are dropped. TprBatch turns them off anyway.
    return [parse_token(t) for t in solution.split() if t[0] not in "xyz"]


class TprSolver:
    """A long-lived TPR process. Use as a context manager."""

    def __init__(self, tpr_dir: Path = TPR_DIR, java: str = "java"):
        tpr_dir = Path(tpr_dir)
        needed = [tpr_dir / "threephase.jar", tpr_dir / "twophase.jar", tpr_dir / "TprBatch.class"]
        missing = [p.name for p in needed if not p.exists()]
        if missing:
            raise FileNotFoundError(f"TPR not built ({', '.join(missing)} missing); run scripts/tpr/setup.sh")
        classpath = f"{tpr_dir / 'threephase.jar'}:{tpr_dir / 'twophase.jar'}:{tpr_dir}"
        self.process = subprocess.Popen(
            [java, "-cp", classpath, "TprBatch", str(tpr_dir)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        self._read_tagged("READY")

    def _read_tagged(self, *tags: str) -> tuple[str, str]:
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"TPR process exited (code {self.process.poll()})")
            tag, _, rest = line.rstrip("\n").partition(" ")
            if tag in tags:
                return tag, rest

    def solve(self, state: np.ndarray) -> tuple[list[str] | None, float]:
        """(our tokens, seconds), or (None, seconds) if TPR failed on this cube."""
        began = time.perf_counter()
        self.process.stdin.write(to_tpr(state) + "\n")
        self.process.stdin.flush()
        tag, rest = self._read_tagged("OK", "ERROR")
        seconds = time.perf_counter() - began
        return (parse_tpr(rest) if tag == "OK" else None), seconds

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            self.process.wait(timeout=30)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def solved_any_orientation(state: np.ndarray) -> bool:
    faces = np.asarray(state).reshape(6, N * N)
    return bool((faces == faces[:, :1]).all())


def make_test_set(count: int = 100, depth: int = 1000, seed: int = 0) -> np.ndarray:
    """Random states, generated exactly as eval_4x4's "ours" test set is."""
    table, tokens = move_table(N), standard_tokens(N)
    rng = np.random.default_rng(seed)
    return np.stack([apply_sequence(solved_state(N), rng.choice(tokens, depth), table) for _ in range(count)])


def evaluate(states: np.ndarray, solver: TprSolver) -> list[dict]:
    """Solve and replay each state in our engine."""
    table = move_table(N)
    records = []
    for i, state in enumerate(states):
        moves, seconds = solver.solve(state)
        solved = moves is not None and solved_any_orientation(apply_sequence(state, moves, table))
        records.append({"index": i, "found": moves is not None, "solved": solved,
                        "moves": len(moves) if moves is not None else None,
                        "seconds": round(seconds, 4),
                        "solution": " ".join(moves) if moves is not None else None})
    return records


def summarise(records: list[dict]) -> dict:
    lengths = [r["moves"] for r in records if r["solved"]]
    return {
        "cubes": len(records),
        "solved": len(lengths),
        "failed": sum(not r["found"] for r in records),
        "found_but_wrong": sum(r["found"] and not r["solved"] for r in records),
        "mean_moves": round(statistics.mean(lengths), 2) if lengths else None,
        "median_moves": statistics.median(lengths) if lengths else None,
        "mean_seconds": round(statistics.mean(r["seconds"] for r in records), 4),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the TPR baseline on random 4x4 states.")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--depth", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", help="write per-cube records and the summary to this path")
    parser.add_argument("--report", action="store_true",
                        help="also write an eval_4x4 report (both move metrics) to runs/eval_4x4/, "
                             "for `python -m cube_rl.eval_4x4 summary`; needs the default test set")
    args = parser.parse_args(argv)

    states = make_test_set(args.count, args.depth, args.seed)
    with TprSolver() as solver:
        records = evaluate(states, solver)
    summary = summarise(records)
    print(json.dumps(summary, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    if args.report:
        from . import eval_4x4

        if (args.depth, args.seed) != (1000, 0):
            parser.error("--report needs the shared test set (--depth 1000 --seed 0)")
        report = eval_4x4.score("ours", [r["solution"] for r in records], [r["seconds"] for r in records],
                                "tpr", limit=args.count, config={"model": "TPR"})
        eval_4x4.print_summary(report, eval_4x4.write_report(report, "TPR"))


if __name__ == "__main__":
    main()

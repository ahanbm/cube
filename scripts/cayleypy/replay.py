"""Replay a CayleyPy 4x4 test log in our engine and report each solution's length.

    python scripts/cayleypy/replay.py third_party/cayleypy-cube/logs/test_p002-t000-santa_444_8192_B262144.json

Exits non-zero if any reported solution fails to solve its scramble in our engine.
"""

import json
import sys
from pathlib import Path

import numpy as np

from cube_rl.cayley import cayley_moves, cayley_turn, layer_permutation, load_states, our_length, to_ours, uqtm_length
from cube_rl.coords import solved_state


def main(log_path: str) -> int:
    dataset = Path(log_path).name.split("_")[1]  # e.g. "p002-t000-santa"
    states = to_ours(load_states(dataset))
    names, _ = cayley_moves()
    solved = solved_state(4)
    bad = 0
    for entry in json.loads(Path(log_path).read_text()):
        i = entry["test_num"]
        if entry["moves"] is None:
            print(f"{i:3d}  not solved by CayleyPy  ({entry['time']} s)")
            continue
        turns = [cayley_turn(names[m]) for m in entry["moves"]]
        state = states[i].copy()
        for turn in turns:
            state = state[layer_permutation(turn)]
        ok = np.array_equal(state, solved)
        bad += not ok
        print(f"{i:3d}  {'solved' if ok else 'NOT SOLVED'} in our engine  "
              f"UQTM {uqtm_length(turns)} (CayleyPy says {entry['solution_length']})  "
              f"ours {our_length(turns)}  ({entry['time']} s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

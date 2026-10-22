# CayleyPy baseline: install and smoke test

CayleyPy's 4×4 solver (Chervov et al. 2025, [khoruzhii/cayleypy-cube](https://github.com/khoruzhii/cayleypy-cube), MIT)
runs in its own environment, pinned to commit `f02604f`, the commit that `cube_rl/cayley.py` was built against.
The checkout and its venv go in `third_party/`, which git ignores.

```bash
scripts/cayleypy/setup.sh                  # NVIDIA GPU (CUDA 12.8 wheels)
TORCH_INDEX=pypi scripts/cayleypy/setup.sh # macOS, CPU only
scripts/cayleypy/smoke.sh gpu [device_id]  # README command: model 444, 3 Santa scrambles, beam 2^18
scripts/cayleypy/smoke.sh cpu              # 1 Santa scramble, beam 2^12, CPU only
```

`smoke.sh` runs CayleyPy's own `test.py`. It then uses `replay.py` to replay each solution in our engine,
through `cube_rl/cayley.py`, and reports the length in both metrics.
A Santa state file name in the log tells `replay.py` which dataset to load.

## Smoke test results (2026-10-22)

Environment: Python 3.12.3, torch 2.9.1+cu128, tqdm 4.70.1, pandas 2.3.3, NVIDIA driver 580.173.02.
The RTX 5090 (sm_120) needs the CUDA 12.8 wheels.

| Run | Device | Beam | Scrambles | Solved | UQTM lengths | Our lengths | Time per cube |
|---|---|---|---|---|---|---|---|
| README command | RTX 5090 | 2^18 | Santa 0–2 | 3/3 | 54, 56, 58 (mean 56.0) | 68, 63, 72 | 23–24 s |
| CPU check | 64-core CPU | 2^12 | Santa 0 | 0/1 | — | — | 369 s (2 attempts × 150 steps) |

All three GPU solutions solve their scrambles when replayed in our engine.
The UQTM count from our converter matches CayleyPy's count for each one.
The CPU run was not expected to solve at beam 2^12. It shows that the weights load and the search runs without CUDA.
The paper's target for step 2 is 58.1 UQTM over the first 20 Santa scrambles at beam 2^18 (Table 3).
At about 24 s per cube on this GPU, that run should take about 8 minutes.

## Test sets and runner (steps 4 and 5)

`cube_rl/eval_4x4.py` holds the shared 4×4 test sets and the runner. The test sets live in `cube_rl/cayley_data/`, in CayleyPy's format:

- `santa`: the 43 Kaggle Santa 2023 scrambles, the set the paper's numbers use.
- `rnd`: CayleyPy's own 100 random-walk states.
- `ours`: 100 states, each 1000 uniformly random moves of our 36-move set, seed 0. A test checks that the file still matches this recipe.

The runner needs the repo's own environment with torch, as well as CayleyPy's from `setup.sh`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "torch==2.9.1" --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e ".[dev]"

.venv/bin/python -m cube_rl.eval_4x4 run --test-set santa --limit 20 --beam 262144
.venv/bin/python -m cube_rl.eval_4x4 run --test-set ours --device-id 1
```

Each run calls CayleyPy's `test.py` on a copy of the test set under a fresh name, so parallel runs never overwrite each other's logs.
It then replays every solution in our engine and writes a report to `runs/eval_4x4/`.
The report records the solve rate, UQTM and our move counts after cancelling redundant moves, seconds per cube, and the config.
It also records the GPU, host, Slurm job and CayleyPy commit.
A cube counts as solved when every face is one colour, which is our goal.
`solved_fixed` says whether it also reached CayleyPy's single target orientation.
The run exits non-zero if any CayleyPy solution fails to solve its cube in our engine.

Time per cube is only comparable between runs on the same GPU type, with nothing else running on it.

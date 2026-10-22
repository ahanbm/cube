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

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

## Smoke test on the Unicorn cluster (RTX 3090)

The CayleyPy runs use RTX 3090s on Cornell's Unicorn cluster, so their timings compare with each other.
The cluster's Slurm commands (`sbatch`, `srun`, `squeue`) only work after you log in to it.

1. **Log in** from campus or the Cornell VPN, using the login node address in the
   [Unicorn guide](https://it.coecis.cornell.edu/?p=2798): `ssh <netid>@<unicorn login node>`.
2. **Clone the repo and switch to this branch.** The repo is private, so git asks for your GitHub
   username and a personal access token (classic, `repo` scope) as the password, unless you've added an SSH key.
   ```bash
   git clone https://github.com/ahanbm/cube.git
   cd cube
   git checkout cayleypy-baseline
   ```
3. **Install CayleyPy, on the login node** (compute nodes may not have internet). This needs `uv`;
   if `setup.sh` says it's missing, install it with `curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env`.
   ```bash
   scripts/cayleypy/setup.sh
   ```
   It downloads about 3 GB into `third_party/`. Its last line says `CUDA available: False` here,
   which is expected: the login node has no GPU.
4. **Run the smoke test on a 3090,** either interactively:
   ```bash
   srun --partition=gpu --gres=gpu:nvidia_geforce_rtx_3090:1 --cpus-per-task=4 --mem=16G --time=00:30:00 --pty bash
   scripts/cayleypy/smoke.sh gpu       # from the repo root, inside that session
   exit                                # give the GPU back
   ```
   or as a batch job, whose output goes to `slurm_out/slurm-<job id>.out` (check progress with `squeue -u $USER`):
   ```bash
   mkdir -p slurm_out && sbatch scripts/cayleypy/smoke.sub
   ```
5. **Check the result.** The first line should name an `NVIDIA GeForce RTX 3090`. The three solutions
   should replay in our engine at about 54, 56 and 58 UQTM moves, as on the 5090:
   solution lengths don't depend on the GPU, apart from occasional one-move differences.
   Note the seconds per cube; that's the 3090 figure the later runs are planned from.

If `smoke.sh` stops with `CUDA not available` on the GPU node, the node's NVIDIA driver is probably too old
for the CUDA 12.8 build. Check its version with `nvidia-smi`, then reinstall with the CUDA 12.6 build
(also supports the 3090) and rerun the smoke test: `TORCH_INDEX=cu126 scripts/cayleypy/setup.sh`.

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

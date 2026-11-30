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
Reproducing the paper means 58.1 UQTM over the first 20 Santa scrambles at beam 2^18 (Table 3).
At about 24 s per cube on this GPU, that run should take about 8 minutes.

## Test sets and runner

`cube_rl/eval_4x4.py` holds the shared 4×4 test sets and the runner. The test sets live in `cube_rl/cayley_data/`, in CayleyPy's format:

- `santa`: the 43 Kaggle Santa 2023 scrambles, the set the paper's numbers use.
- `rnd`: CayleyPy's own 100 random-walk states.
- `ours`: 100 states, each 1000 uniformly random moves of our 36-move set, seed 0. A test checks that the file still matches this recipe.

On Unicorn, the job files run it with CayleyPy's environment from `setup.sh`, since it only needs NumPy and torch.
To run it elsewhere, build the repo's own environment:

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

## Running the CayleyPy baseline on Unicorn

Everything below assumes the smoke test above has passed. Run each command from the repo root on the
Unicorn login node. Every job asks for an RTX 3090 (`nvidia_geforce_rtx_3090`), so all CayleyPy timings
come from one GPU type; time our own solvers on 3090s too.

**Checking on jobs.** `squeue -u $USER` lists your queued and running jobs (`PD` pending, `R` running);
a finished job disappears from it. Each job's output is in `slurm_out/slurm-<job id>.out`, and every
evaluation also writes a JSON report to `runs/eval_4x4/`. Cancel a job with `scancel <job id>`.
`runs/` isn't in git, so copy anything you want to keep (e.g. with `scp`) and record the numbers here.

### Reproduce the paper's result

The pretrained model 444 on the first 20 Santa scrambles. The paper reports 58.1 UQTM at beam 2^18 and
54.7 at 2^20, all solved. Beam 2^20 needs about 4× the time and memory; if it runs out of the 3090's
24 GB, record that rather than changing other settings.

```bash
mkdir -p slurm_out
sbatch --export=ALL,TEST_SET=santa,LIMIT=20,BEAM=262144 scripts/cayleypy/eval.sub
sbatch --time=08:00:00 --export=ALL,TEST_SET=santa,LIMIT=20,BEAM=1048576 scripts/cayleypy/eval.sub
```

`eval.sub` takes these settings, all optional: `TEST_SET` (santa, rnd or ours), `LIMIT` (first N cubes),
`BEAM`, `MODEL_ID` and `EPOCH` (default: the pretrained 444 and 8192), `NUM_STEPS` and `NUM_ATTEMPTS`.
Its default time limit is 4 hours; change it with `sbatch --time=HH:MM:SS`.

### Beam-width sweep

Solution length against time per cube at several beam widths, on the 43 Santa scrambles and the first 50
of ours: the curve our solvers are compared against at equal search time. Give it the smoke test's
seconds per cube at beam 2^18 on the 3090; it sizes each job's time limit from that. Check the commands
first with `--dry-run`, then submit:

```bash
scripts/cayleypy/sweep.sh 70 --dry-run      # replace 70 with the smoke test's seconds per cube
scripts/cayleypy/sweep.sh 70
```

It sweeps beams 2^14, 2^16, 2^18 and 2^20 by default. Change that with the environment, e.g.
`BEAMS="16384 65536" TEST_SETS=santa OURS_LIMIT=100 scripts/cayleypy/sweep.sh 70`.

### Results table and chart

```bash
PYTHONPATH=. third_party/cayleypy-cube/.venv/bin/python -m cube_rl.eval_4x4 summary
```

This collects every report in `runs/eval_4x4/` into `runs/eval_4x4/summary/`: `summary.csv`,
`summary.md` (a Markdown table), and `summary.png` (length against time, one panel per test set)
if matplotlib is installed. To install it in CayleyPy's environment:
`uv pip install --python third_party/cayleypy-cube/.venv/bin/python matplotlib`.

### Retraining CayleyPy on our budget

The pretrained model saw about 8.2 billion training examples. The fair comparison retrains it with the
same budget as each of our own 4×4 networks. Each CayleyPy epoch trains on about 1 million random-walk
states, so epochs ≈ millions of training examples.

1. **Measure the speed** with a short run (16 epochs, model 444's architecture):
   ```bash
   sbatch --export=ALL,EPOCHS=16 scripts/cayleypy/train.sub
   ```
   When it finishes, its output and `runs/cayley-train/<job id>/budget.json` give `seconds_per_epoch`.
2. **Train on the agreed budget.** For a budget of H GPU-hours on a 3090, use
   EPOCHS ≈ H × 3600 ÷ seconds_per_epoch, and a time limit with some headroom. For example, 8 hours
   at 45 s per epoch is 640 epochs:
   ```bash
   sbatch --time=09:30:00 --export=ALL,EPOCHS=640 scripts/cayleypy/train.sub
   ```
   Other settings: `HD1`, `HD2`, `NRD` (default 1010, 592, 4: model 444's architecture), `BATCH`,
   `K_MAX`, `LR`. `budget.json` records the model id, epochs, training examples and GPU-hours used.
   Weights are saved at epochs 1, 2, 4, 8, … and at the last epoch.

   The `gpu` partition is preemptible: a lab's own partition (higher priority tier) can take its node
   back at any time. `train.sub` therefore trains through `scripts/cayleypy/train_resumable.py`
   (CayleyPy's own model and Trainer, plus checkpoints). It saves a checkpoint (weights, Adam state,
   epoch, model id, RNG) every `CKPT_EVERY` epochs (default 100) and when Slurm sends SIGTERM. The
   job is submitted with `--requeue`, so after a preemption Slurm reruns it under the same job id
   and it resumes from the checkpoint under the same model id. `gpu_hours` in `budget.json` counts
   training time summed over attempts. A job that hits its time limit is not requeued, but a new
   job picks up its checkpoint:
   ```bash
   sbatch --time=09:30:00 --export=ALL,EPOCHS=640,OUT=$PWD/runs/cayley-train/<old job id> scripts/cayleypy/train.sub
   ```
3. **Evaluate it** exactly like the pretrained model; the job prints the command, e.g.
   ```bash
   sbatch --export=ALL,MODEL_ID=<model id>,EPOCH=640,TEST_SET=santa,LIMIT=20 scripts/cayleypy/eval.sub
   MODEL_ID=<model id> EPOCH=640 scripts/cayleypy/sweep.sh <seconds per cube>
   ```

### Scoring another solver's solutions

Our staged solver, the unstaged control and TPR can be put in the same table: write their solutions
for a test set as JSON, one entry per cube, in our move notation (`null` when nothing was found):

```json
[{"moves": "R Uw2 F' D", "seconds": 1.8}, {"moves": null, "seconds": 30.0}]
```

```bash
PYTHONPATH=. third_party/cayleypy-cube/.venv/bin/python -m cube_rl.eval_4x4 score \
    --solver staged --test-set ours --limit 50 --solutions staged_ours.json --config '{"model": "v1"}'
```

Every solution is replayed in our engine, and the report goes to `runs/eval_4x4/` next to CayleyPy's,
so `summary` includes it. From Python, `cube_rl.eval_4x4.score(...)` does the same.
The report records the machine `score` runs on as the solver's device. If the solutions came from
another machine, say which with `--device "RTX 3090"` (or the CPU's name): times only compare between
solvers run on the same hardware.

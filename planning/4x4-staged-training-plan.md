# 4x4 Staged DAVI Training Plan (Stage 1 & Stage 2)

This document summarizes the implementation for training and evaluating the learned heuristics for the first two stages of the 4x4x4 reduction solver (`centers` and `edges`).

---

## Overview

The staged 4x4 solver (`cube_rl/staged.py`) solves a scrambled 4x4x4 in four phases:

1. **Stage 1 (`centers`)**: Solve all 24 center stickers into a valid real-cube colour layout (`stages.centers_solved`), using all 36 outer + wide moves.
2. **Stage 2 (`edges`)**: Pair all 24 wing pairs while keeping centers solved (`stages.is_reduced = centers_solved & edges_paired`), using all 36 outer + wide moves.
3. **Stage 3 (`parity`)**: Fix OLL/PLL parity deterministically (`stages.fix_parity`), no search or training needed.
4. **Stage 4 (`finish`)**: Project to the equivalent 3x3 (`stages.to_3x3`) and solve with outer turns only (reusing a trained 3x3 DAVI checkpoint).

Stage 1 and Stage 2 networks are **independent to train** — Stage 2 does not require a Stage 1 checkpoint during training, and checkpoints for `centers`, `edges`, and `finish` can be loaded in any combination in `StagedSolver.from_checkpoints`.

---

## Stage 1: Centers (`stage="centers"`)

Merged in PR #10 (`6ce0449`).

### Core Changes
- **Stage goal & view (`cube_rl/stages.py`)**:
  - `centers_solved(states)` and `center_view(states)` project `(..., 96)` states to the 24 center stickers (`144`-dim one-hot) and check per-face uniformity plus valid 3x3 orientation layouts (`valid_layouts()`), caching index/layout tensors per device via `_like()`.
- **DAVI support (`cube_rl/davi.py`)**:
  - Added `stage: str | None = None` to `DaviConfig` and `_resolve_stage(stage, engine)` returning `(goal_fn, view_fn, num_input_stickers)`.
  - Threaded `goal` and `view` through `compute_targets()`, `greedy_solve()`, `DaviTrainer._encode()`, `DaviTrainer.step()`, and `DaviTrainer.evaluate()`.
- **Search & solver wiring (`cube_rl/search.py`, `cube_rl/staged.py`)**:
  - Added `view=None` to `net_heuristic(net, chunk=0, view=None)` so search expands full 96-sticker states while projecting to the stage's view before `one_hot(...)`.
  - Added `StagedSolver.from_checkpoints(centers=..., finish=...)` and `--centers-checkpoint` CLI flag.
- **L40 training script (`cube_rl/train_4x4_stage1_l40.sh`)**:
  - Runs `python -u -m cube_rl.train --n 4 --stage centers` with `ITERATIONS=60000`, `BATCH_SIZE=10000`, `MAX_SCRAMBLE=25`, `UPDATE_REL_THRESHOLD=0.08`, outputting to `runs/4x4-stage1-l40`.

---

## Stage 2: Edges (`stage="edges"`)

Implemented on branch `4x4-stage2`.

### Core Changes
- **DAVI stage resolution (`cube_rl/davi.py`)**:
  - Added `"edges"` to `SUPPORTED_STAGES` and `_resolve_stage`:
    - Goal: `stages.is_reduced` (`centers_solved & edges_paired`)
    - View: `stages.edge_view` (24 center stickers + 48 wing stickers = 72 stickers, `432`-dim one-hot)
- **Mixed scramble distribution (`cube_rl/davi.py`)**:
  - Added `DaviTrainer._build_stage2_perms()`, `_stage2_scrambles()`, and `_sample_training_states()`.
  - For `stage="edges"`, each training batch mixes **50% `engine.random_scrambles`** (all 36 moves from solved, depth `1..max_scramble`) and **50% `_stage2_scrambles`** (outer turns + `stages.CENTER_PRESERVING_MACROS`, depth `1..max_scramble`).
  - *Why both*: `_stage2_scrambles` matches the `centers_solved` distribution Stage 2 sees at solve time, while `random_scrambles` covers the `1..K`-move neighborhood of `is_reduced` including intermediate states where wide turns temporarily break centers during edge-pairing macros.
- **Solver wiring (`cube_rl/staged.py`)**:
  - Added `edges=None` to `StagedSolver.from_checkpoints` (validating `n == 4` and `stage == "edges"`) and `--edges-checkpoint` to the CLI.
- **L40 training script (`cube_rl/train_4x4_stage2_l40.sh`)**:
  - Runs `python -u -m cube_rl.train --n 4 --stage edges` with `ITERATIONS=60000`, `BATCH_SIZE=10000`, `MAX_SCRAMBLE=25`, `UPDATE_REL_THRESHOLD=0.08`, outputting to `runs/4x4-stage2-l40`.

---

## Verification & Usage

### Unit Tests
- `cube_rl/tests/test_davi.py`: validates `stage="centers"` and `stage="edges"` targets, training, evaluation, checkpoint resume, CLI parsing, and Stage 2 mixed scramble sampling.
- `cube_rl/tests/test_staged.py`: validates loading Stage 1 (`centers`) and Stage 2 (`edges`) checkpoints in `StagedSolver.from_checkpoints` and rejecting mismatched stage checkpoints.

Run tests:
```bash
python -m pytest cube_rl/tests/test_davi.py cube_rl/tests/test_staged.py cube_rl/tests/test_stages.py
```

### Training & Evaluation Commands
```bash
# Stage 1 (Centers)
./cube_rl/train_4x4_stage1_l40.sh

# Stage 2 (Edges) - independent of Stage 1 training
./cube_rl/train_4x4_stage2_l40.sh

# Evaluate combined staged solver
python -m cube_rl.staged \
  --centers-checkpoint runs/4x4-stage1-l40/checkpoint.pt \
  --edges-checkpoint runs/4x4-stage2-l40/checkpoint.pt \
  --finish-checkpoint runs/3x3-l40-120k/checkpoint.pt \
  --depth 10 --count 5
```

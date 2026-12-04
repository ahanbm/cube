# 4x4 results: staged solver vs. baselines

All three solvers run on the shared `ours` test set: 100 states, each 1000 uniformly
random moves of our 36-move set, seed 0 (`cube_rl/cayley_data/p002-t000-ours.pt`).
Every solution is replayed in our engine before it counts as solved.

| Solver | What it is | Solved | Moves, our metric | Moves, UQTM | Time per cube | Hardware |
|---|---|---:|---:|---:|---:|---|
| TPR | classical: hand-designed phases, lookup tables, min2phase finish | 100 / 100 | **44.5** | 77.7 | 0.15 s | Apple M-series CPU |
| CayleyPy (best retrained model) | one network for the whole cube, large beam search | 100 / 100 | 77 | **58** | 82 s | RTX 3090 |
| Staged (ours) | learned centers, hand-coded edge pairer, parity algorithms, learned 3x3 | 98 / 100 | 81 | 115 | 4.8 s | RTX 3090 |

Staged moves by stage (mean): centers 13.6, edge pairing 34, parity 16, 3x3 finish 18.5.
Its two failures are both at the centers stage.

## The two metrics

| Move | Our metric | UQTM (CayleyPy's) |
|---|---:|---:|
| outer quarter turn, `R` | 1 | 1 |
| outer half turn, `R2` | 1 | 2 |
| wide quarter turn, `Rw` (two layers) | 1 | 2 |
| wide half turn, `Rw2` | 1 | 4 |
| inner slice quarter turn, `r` | 2 (`Rw R'`) | 1 |

- **Our metric** counts every outer or wide turn as 1, quarter or half. It is the move set
  our solvers search over, and it has no inner slices.
- **UQTM** counts every single-layer quarter turn as 1. It is the move set CayleyPy searches
  over, and the metric its paper reports.

Neither is neutral: each favours the solver that searches in it. TPR and the staged solver use
many wide and half turns, which UQTM charges 2 to 4 each. CayleyPy uses inner slices, which
our metric charges 2. The ranking flips between them:

- our metric: TPR 44.5 < CayleyPy 77 < staged 81
- UQTM: CayleyPy 58 < TPR 77.7 < staged 115

Report both. The staged solver is longest in both.

## Sources and reproducing

- TPR: `python -m cube_rl.tpr --count 100 --depth 1000 --report` (needs `scripts/tpr/setup.sh`).
- CayleyPy and staged: the RTX 3090 runs reported in PR #15 (`scripts/cayleypy/eval.sub`,
  `scripts/staged/eval.sub` with `EDGES=pairer FINISH_SEARCH=beam`).
- A 5-cube CPU check of the staged solver (A* finish, 5M nodes) solved 4, at 81.8 moves in our
  metric and 114.8 UQTM, matching the 3090 run.
- `python -m cube_rl.eval_4x4 summary` tabulates every report in `runs/eval_4x4/`, in both metrics.
- Times are not directly comparable: TPR ran on a laptop CPU, the others on an RTX 3090.

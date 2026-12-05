# 4x4 results: staged solver vs. baselines

All three solvers run on the shared `ours` test set: 100 states, each 1000 uniformly
random moves of our 36-move set, seed 0 (`cube_rl/cayley_data/p002-t000-ours.pt`).
Every solution is replayed in our engine before it counts as solved.

| Solver | What it is | Solved | Moves, our metric | Moves, UQTM | Time per cube | Hardware |
|---|---|---:|---:|---:|---:|---|
| TPR | classical: hand-designed phases, lookup tables, min2phase finish | 100 / 100 | **44.5** | 77.7 | 0.15 s | Apple M-series CPU |
| CayleyPy (best retrained model) | one network for the whole cube, large beam search | 100 / 100 | 77.2 | **58.2** | 81.5 s | RTX 3090 |
| Staged (ours) | learned centers, hand-coded edge pairer, parity algorithms, learned 3x3 | 98 / 100 | 77.8 | 119.2 | 4.5 s | RTX 3090 |

Staged moves by stage (mean): centers 13.6, edge pairing 34, parity 12.4, 3x3 finish 18.5.
Its two failures are both at the centers stage. Median time per cube: staged 4.3 s, CayleyPy 81.4 s.

### The OLL parity sequence trades one metric for the other

The staged row uses the 15-move wide-turn OLL parity sequence (PR #19). Before it, with the
22-move inner-slice form, the staged solver scored 81.1 moves in our metric and 114.7 UQTM
(same 100 cubes, RTX 3090, 98 / 100, 4.8 s). The other stages' move counts did not change.

| OLL parity sequence | Our metric | UQTM |
|---|---:|---:|
| `Rw2 R2 B2 U2 Lw L' U2 Rw' R ...` (inner-slice form, before) | 22 | 25 |
| `Rw2 B2 U2 Lw U2 Rw' U2 Rw U2 F2 Rw F2 Lw' B2 Rw2` (now) | 15 | 34 |

About half the cubes need it, so the parity step fell from 16.3 to 12.4 moves in our metric
while UQTM rose by about 4.5. The time difference (4.8 s to 4.5 s) is within run-to-run variation.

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

- our metric: TPR 44.5 < CayleyPy 77.2 ≈ staged 77.8
- UQTM: CayleyPy 58.2 < TPR 77.7 < staged 119.2

Report both. In our metric the staged solver now matches CayleyPy at about 18x the speed; in
UQTM it is the longest of the three.

## Sources and reproducing

- TPR: `python -m cube_rl.tpr --count 100 --depth 1000 --report` (needs `scripts/tpr/setup.sh`).
- CayleyPy and staged: RTX 3090 runs (`scripts/cayleypy/eval.sub`, `scripts/staged/eval.sub`
  with `EDGES=pairer FINISH_SEARCH=beam`); the staged row is `main` after PRs #18 and #19.
- `python -m cube_rl.eval_4x4 summary` tabulates every report in `runs/eval_4x4/`, in both metrics.
- Times are not directly comparable: TPR ran on a laptop CPU, the others on an RTX 3090.

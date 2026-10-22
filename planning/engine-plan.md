# Cube engine foundation for the staged 4×4 solver

## Revisions

*2026-10-18.* Restored here from a machine-local plan file (approved 2026-09-17) that had
since been deleted. Everything below the revision log is the approved plan as written, except
the CayleyPy open item, which is marked as revised.

- **Status.** Session 1 is done: [PR #1](https://github.com/ahanbm/cube/pull/1), unreviewed as
  of this date. Session 2 is done on the stacked branch `cube-rl-batched-engine-davi`: batched
  torch engine, MPS benchmark (~58M successors/s on a 4×4), and the visualizer `?moves=`
  round-trip, verified byte-for-byte. The proposal's Task 2 training-loop skeleton is built on
  top of it, with two 6,000-iteration 2×2 runs (~35 min each on MPS). Session 4's exact table
  is built (histograms match the published HTM and QTM counts exactly). Scored against it,
  greedy descent solves 10.2% (DeepCubeA's absolute target-update rule), 19.2% (relative rule)
  and 19.1% (relative rule + 30-move scrambles) of uniformly random 2×2 positions. All three
  networks are near-exact up to ~6–7 moves from solved and flat beyond, topping out at ~7.5
  where the true range is 8–11. The 82.4% / 86.2% first reported were measured on the training
  scramble mix (1–15 moves, averaging only 4.6 from solved) and should not be quoted.
  **The ceiling's cause is open.** Deeper scrambles put hard positions into training but did
  not lift it, so it is not the scramble depth; the candidates are DAVI's value propagation
  and network capacity. Session 3 has not started.
- **Decision: the goal test is "every face one colour",** not equality with the canonical
  solved state. On a 2×2, and on a 4×4 with wide moves, `U D'` / `Uw Dw'` are whole-cube
  rotations, so canonical equality would call a solved cube unsolved and give DAVI wrong
  targets. 2×2 distances under this test still equal the fixed-corner BFS distances, so
  Session 4 still validates it.
- **Open for Session 3 (flagged, not changed below):**
  - `project_centers` states its goal as equality with `repeat(arange(6), 4)`, which has the
    same rotation problem once wide moves are in the move set.
  - `project_edges` takes "every wing home" as its goal. That means edges *fully solved*, not
    *paired*, which leaves stage 3 with only corners and drifts from the proposal's reduction
    method (pair edges, then finish as a 3×3).
- **CayleyPy:** don't drop it; only the headline reproduction is out of reach. See the revised
  open item below.

## Context

CS 4701 semester project (Natalie Leung, Ahan Mishra, Anvi Savant). Research question:
**when compute is limited (<100 GPU hours), does human-designed reduction structure beat
brute-force learning on a 4×4×4 Rubik's Cube?** Method is DeepCubeA — a net trained by Deep
Approximate Value Iteration (DAVI) to predict cost-to-go, used as `h(x)` in Batch Weighted A*.
The staged solver decomposes the cube the human way (centers → edge pairing → finish as 3×3);
the control is an unstaged net trained end-to-end at an identical budget.

The repo `ahanbm/cube` currently holds only a 3×3 Three.js visualizer (~2k lines JS, Vite).
Week-1 Task 3 (visualizer) is done; Tasks 1 and 2 (simulator, training loop) do not exist.
Two facts shape this plan:

- `src/engine/cubeState.js` stores state as Three.js `Vector3`/`Quaternion` per cubie with
  `-1,0,1` hardcoded. It is unusable for ML — DAVI needs millions of batched transitions/sec.
  A separate Python engine is required; the JS engine stays as-is for rendering.
- `src/engine/solver.js` is **not a solver**. `getSolutionMoves()` (solver.js:103-119) inverts
  the cube's own move history; it cannot solve an imported state. Nothing there is reusable.

**Scope of this plan: the engine only** — the N-agnostic cube simulator, its test suite, and
2×2 BFS ground truth. Not the network, DAVI loop, or search. This is deliberate: the engine is
the single dependency of everything downstream, and a subtly wrong move table silently poisons
every result for the rest of the semester. The 2×2 exact-distance table (timeline: Sep 21–27)
is pulled forward because its 3.67M-state space gives ground truth to validate DAVI against
before any GPU hours are spent.

## Working rhythm

This is a semester-long project and the goal is each piece done properly, not speed. The engine
below is therefore split into four sessions with a verifiable deliverable each. **This session
does Session 1 only** — stop there, review, then decide whether to continue.

| Session | Deliverable | Done when |
|---|---|---|
| **1** | `coords.py`, `moves.py`, `notation.py`, their tests, packaging skeleton | Move tables provably correct for N=2,3,4 against the JS engine |
| 2 | `engine.py` — batched torch API, device select, throughput benchmark | `expand` benchmarked on MPS; scramble round-trips in the visualizer |
| 3 | `projections.py`, `encoding.py` | Projection homomorphism test green for all three stages |
| 4 | 2×2 full BFS exact-distance table | Exactly 3,674,160 states, HTM depth histogram maxing at 11 |

Sessions 2–4 are sketched below for context but are not authorized by this plan.

## Session 1 — coordinates, move tables, notation

The highest-risk code in the project. Everything downstream inherits its bugs, and those bugs
are silent: a wrong move table still produces plausible-looking training curves. It gets its own
session and an aggressive test suite before anything is built on it.

Deliverable: given any `N ∈ {2,3,4}` and any legal move token, a permutation array that is
correct, verified against an independent implementation, and cached.

## Approach

New top-level `cube_rl/` package in the same repo. Vite only bundles the module graph reachable
from the root `index.html`, so a sibling Python directory cannot affect the build.

### State encoding — `cube_rl/coords.py`

`uint8[6N²]`, face-major in order **U, D, L, R, F, B** (matching the JS key order), index
`f*N² + r*N + c`. Values are **color ids 0–5, not piece ids** — this gives 4×4 center-piece
indistinguishability for free rather than needing canonicalization.

Generalize the JS integer coords to an odd-integer ladder `L = [-(N-1), -(N-3), …, N-1]`
(N=3 → `[-2,0,2]`, i.e. the JS `[-1,0,1]` scaled ×2). Even and odd N then share one code path
and every rotation is an exact integer matrix op — no floats, no `Math.round` correction like
`cubeState.js:36-38`. Row/col orientation per face follows the existing `getFacelets()`
convention (cubeState.js:161-234) generalized to N, so an N=3 state is byte-identical to the
visualizer's facelet output under the color map `U→0 … B→5`.

Batch layout `(B, 6N²)` row-major keeps each state contiguous.

### Move tables — `cube_rl/moves.py`

Generate programmatically at import and cache to `.npz`; do not hand-write 4×4 tables.

1. Enumerate stickers: for each face normal `n`, each sticker center `p` (two coords from the
   ladder, third `= ±N`). Compute `idx(p, n)`. Assert bijection onto `0..6N²-1`.
2. A move is `(axis, layers, k)`. Its rotation is the integer matrix `Rot(axis, k)`.
3. For each sticker with `p·axis ∈ layers`: `perm[idx(Rot·p, Rot·n)] = idx(p, n)`.
   Stickers outside `layers` map to themselves. Semantics: `new = old[perm]`.
4. Derive `X2` and `X'` as `k=2,3` through the same routine rather than by composing, so that
   composition remains an independent test.
5. Pin handedness once by asserting `R` at N=3 reproduces a golden facelet fixture captured
   from the JS engine.

**Move set.** 4×4 gets 36 tokens: 18 outer + 18 wide (`Uw` = layers `{N-1, N-3}`). Inner slices
are excluded as redundant (`2U = Uw·U'`); 36 generates the full group and matches WCA notation.
Accept `u` as an input alias, always emit `Uw`. N=3 uses the 18 outer tokens, which round-trip
verbatim into the existing JS `MOVE_DEFS` (constants.js:62-120). Per-stage move sets are named
index subsets of the shared table.

### Batched API — `cube_rl/engine.py` *(Session 2)*

```python
apply_move(states: Tensor[B,S], move_ids: Tensor[B]) -> Tensor[B,S]
expand(states: Tensor[B,S], move_set) -> Tensor[B,M,S]      # DAVI hot loop
random_scrambles(batch, max_len, move_set, generator) -> (states, depths)
is_goal(states) -> Tensor[B]
```

`expand` is the performance-critical one: `states[:, PERM_FLAT].view(B, M, S)` with `PERM_FLAT`
of shape `(M*S,)` — a single `index_select`, no Python loop over moves.

**Torch, not NumPy**, with device auto-select (`cuda` → `mps` → `cpu`). DAVI's successor states
must reach the network without leaving the device; a NumPy engine forces a host round-trip per
iteration that dominates runtime. A tiny pure-NumPy reference engine is kept for tests only.

### Stage projections — `cube_rl/projections.py` *(Session 3)*

Each stage's net sees a projected state, so its goal collapses to a single state and DAVI
applies unmodified. All projections are index gathers (`states[:, IDX]`), hence free and
provably homomorphic.

| Projection | Dim | Goal |
|---|---|---|
| `project_centers` | 24 | `== repeat(arange(6), 4)`; space ≈ 3.2e12 |
| `project_edges` | 72 | 48 wings **+ 24 centers**; centers solved and every wing home |
| `project_to_3x3` | 54 | emits an N=3 state in the JS layout |

**Stage 2 must include the 24 centers.** Edge-pairing moves wreck centers, so a centers-blind
stage-2 net would be rewarded for destroying stage 1's work.

**`project_to_3x3` is a restriction, not an abstraction** — only well-defined on already-reduced
states. Do not describe it as a pattern database in the report; the other two are.

### Net input encoding — `cube_rl/encoding.py` *(Session 3)*

`F.one_hot(proj.long(), 6).flatten(1).float()` → stage 1 = 144, stage 2 = 432, stage 3 = 324,
unstaged 4×4 = 576. Embeddings buy nothing at 6 categories. For stage 3 specifically,
DeepCubeA's 20×24 = 480 cubie encoding is strictly more informative than facelet one-hot and
is worth benchmarking against it.

### Tests — `cube_rl/tests/`

Correctness here is load-bearing for the whole semester, so this is not a token suite.

**Session 1** (all run for N = 2, 3, 4):

- `perm` is a bijection for every move; `m · m⁻¹ = id`
- quarter turns have order 4, doubles order 2, `(R U R' U')` order 6
- disjoint moves commute (`R L == L R`)
- sticker multiset invariant under all moves
- 1000 random moves then the reversed inverse sequence returns to solved
- `X2` and `X'`, generated directly at `k=2,3`, equal the composition of `X` with itself
- 3×3 superflip reachable
- wide-move identity at N=4: `Uw == U · (inner slice)`, verified against an independent
  slice-only construction
- **golden fixtures**: ~200 random sequences cross-checked against `getFacelets()` output
  captured from the JS engine via a small one-off Node script. This is the independent
  implementation that makes the rest trustworthy — without it the Python tests only prove
  self-consistency.

**Later sessions**: projection homomorphism `project(apply(s, m)) == apply_proj(project(s), m)`
(Session 3); 2×2 full BFS = 3,674,160 states with HTM depth maxing at 11, QTM 14 (Session 4).

### Packaging

`pyproject.toml` (setuptools, editable install — tests need the package importable), not
`requirements.txt`. Torch `>=2.6` for Python 3.13 wheels with working MPS. Setup:
`conda create -n cube python=3.13 && pip install -e ".[dev]"`.

Add to `.gitignore`: `__pycache__/`, `*.pyc`, `.venv/`, `*.egg-info/`, `cube_rl/data/`,
`*.pt`, `*.pth`.

## Files — Session 1 only

**New**
- `cube_rl/coords.py` — ladder coords, sticker enumeration, `idx(p, n)`
- `cube_rl/moves.py` — permutation-table generation and `.npz` cache
- `cube_rl/notation.py` — token parsing, `u`→`Uw` aliasing, per-stage move subsets
- `cube_rl/tests/` — the Session 1 suite above
- `cube_rl/tests/fixtures/js_facelets.json` — golden data captured from the JS engine
- `pyproject.toml`

**Modified** — `.gitignore` only

The JS visualizer is untouched. Adding `Uw` entries to `MOVE_DEFS` with multi-layer support
(the field already documents "or array if multi-layer", constants.js:60) is needed before the
visualizer can play back 4×4 solutions — follow-on work, not part of this plan.

## Verification — Session 1

1. `conda create -n cube python=3.13 && pip install -e ".[dev]"` succeeds. NumPy only at this
   stage; torch is not needed until Session 2.
2. `pytest cube_rl/tests/ -v` — full Session 1 suite green for N = 2, 3, 4.
3. The golden fixtures actually came from the JS engine, not from the Python implementation.
   I will write the Node capture script and show you its output before the comparison test is
   written, so the test cannot be quietly fitted to whatever Python produces.
4. `npm run build` still succeeds, confirming the Python directory did not disturb Vite.

Done means: the move tables are correct and independently verified. Nothing is built on top of
them until that holds.

## Open items for the team

- **Parity breaks stage 3's closure.** A reduced 4×4 can sit in OLL/PLL parity, which is
  unsolvable within the outer-move subgroup. Stage 3 needs either parity detection plus a fixed
  macro applied before search, or a parity-fixing macro admitted as a single extra "move".
  Without this the staged solver's solve rate is silently capped. The timeline puts this at
  Oct 12–18; the engine should expose a parity check from the start.
- **The staged solution is not admissible.** Stage costs do not sum to a lower bound on the 4×4
  optimum, so frame the comparison as solve rate and solution length under a fixed budget —
  not optimality.
- **The evaluation needs a matched baseline** *(revised 2026-10-18)*. Answering "does reduction
  beat brute learning at fixed compute" requires an unstaged net *you train yourselves* at
  identical budget. CayleyPy can't serve as that control because it uses a different method
  (a random-walk-trained net plus beam search), but it stays in as a secondary comparison:
  - Run the **pretrained 4×4 weights** that ship in the CayleyPy repo
    (github.com/k1242/cayleypy-cube, `weights/p002-t000_444_e08192.pth`,
    `test.py --model_id 444`) as a reference baseline.
  - **Retrain its single-model config at our budget.** The repo README reports a lightweight
    4×4 config training in ~1.5 min on one H100 (94% solved, ~65 moves); the paper's best
    single model (10-layer ResMLP, 4M params) reaches 100% at 48.98 moves.
  - Only the paper's **headline result is out of reach**: 46.51 moves from a 29-model
    ensemble, each trained on 8B states and searched with beam width 2^24 on an 80 GB GPU.
  - CayleyPy runs on CUDA or CPU only, with no MPS support, so in practice it needs Colab or
    G2 and depends on the compute decision below.

  These repo and paper figures come from a 2026-10-18 check and should be re-verified before
  being quoted in a report. Suggested status-report wording: "run pretrained CayleyPy 4×4 as a
  reference baseline, and retrain its single-model config at our budget."
- **Compute is still unknown.** Code is written device-agnostic, but whether Cornell G2 / Colab
  is available determines checkpointing and job-submission design for the training scripts.
- `README.md` describes an "Algorithmic Solver" using "algebraic group reduction" with
  Cross/F2L/OLL/PLL phases. `groupSolutionSteps()` (solver.js:124-157) chops the move list into
  four equal chunks and labels them. Worth correcting before it is graded — separate, optional.

## Not doing yet

Sessions 2–4 above (batched torch API, projections, 2×2 BFS), and beyond them the network
architecture, DAVI loop, Batch Weighted A*, CayleyPy install, and eval harness.

Nothing is committed or pushed to the shared team repo without your say-so — Natalie and Ahan
should know a Python package is landing in `ahanbm/cube` before it appears there.

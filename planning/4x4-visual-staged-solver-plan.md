# Visual 4×4 Staged Solver Implementation Plan

Enable 4×4 cube visualization, wide-move interaction/animation, and stage-by-stage AI solving (`centers → edges → parity → finish`) in the web visualizer.

---

## Current State & Gaps

1. **Backend (`server.py` / `cube_rl/serve.py`)**:
   - `server.py` (proxied at `/api` by `vite.config.js` on port `5001`) only handles 3×3 (`54`-int facelets) and 2×2 (`24`-char facelets).
   - `StagedSolver` (`cube_rl/staged.py`) is not yet wired into `server.py` or `cube_rl/serve.py`.
2. **JS Cube Engine (`src/engine/cubeState.js`, `src/engine/constants.js`)**:
   - `CubeState.setSize(size)` only supports `2` (`[-1, 1]`) and `3` (`[-1, 0, 1]`).
   - `Cubie` assigns stickers at `±1` and `getCubiesForMove` matches a single `layer`. Neither supports `[-3, -1, 1, 3]` (4×4 ladder) or multi-layer wide moves (`Uw`, `Dw`, `Lw`, `Rw`, `Fw`, `Bw` and their `'` / `2` variants).
3. **Renderers (`src/graphics/rubiksRenderer.js`, `src/graphics/net2dRenderer.js`)**:
   - Need to support 4×4 cubie/sticker layout and wide-move group rotations without breaking 2×2 and 3×3.
4. **UI (`index.html`, `src/main.js`, `src/engine/aiClient.js`)**:
   - `#size-toggle` only has `3×3` and `2×2` buttons.
   - `AiSolverClient` / `main.js` only expects flat `moves` arrays and doesn't display per-stage breakdown (`centers`, `edges`, `parity`, `finish`) or wide-move controls.

---

## Implementation Plan

### 1. Backend: Expose `StagedSolver` via REST API (`server.py`, `cube_rl/serve.py`)
- **Load `StagedSolver` on startup in `server.py`** (configurable via env vars / CLI flags):
  - `CUBE_4X4_CENTERS_CHECKPOINT` (default: `runs/4x4-stage1-l40/checkpoint.pt` if present, else hand-written `centers_heuristic`)
  - `CUBE_4X4_EDGES_CHECKPOINT` (default: `runs/4x4-stage2-l40/checkpoint.pt` if present, else hand-written `edges_heuristic`)
  - `CUBE_CHECKPOINT` (reused for `finish` stage: `runs/3x3-l40-120k/checkpoint.pt`)
- **Extend `POST /api/solve`** to accept `96`-sticker 4×4 states (either 96-element int array `[0..5]` or 96-char facelet string `U..B`, matching `cube_rl/coords.py` `FACE_ORDER = ("U", "D", "L", "R", "F", "B")` and row-major sticker order):
  - Run `staged_solver.solve(state)`.
  - Return:
    ```json
    {
      "success": true,
      "moves": ["..."],
      "steps": 42,
      "seconds": 1.23,
      "stages": [
        {"name": "centers", "solved": true, "moves": ["..."], "nodes": 1200, "seconds": 0.31},
        {"name": "edges", "solved": true, "moves": ["..."], "nodes": 8400, "seconds": 0.72},
        {"name": "parity", "solved": true, "moves": ["..."], "nodes": 0, "seconds": 0.001},
        {"name": "finish", "solved": true, "moves": ["..."], "nodes": 450, "seconds": 0.20}
      ]
    }
    ```
  - If a stage fails, return HTTP `200` with `success: false`, `failed_stage`, and partial `stages` so the UI can report which stage timed out / hit `max_nodes`.
- **Update `/api/status`** to report loaded 4×4 stage checkpoints (`centers`, `edges`, `finish`) and device.

### 2. JS Cube Engine: 4×4 State & Wide Moves (`src/engine/constants.js`, `src/engine/cubeState.js`)
- **Generalize `CubeState.setSize(size)`**:
  - For `size === 4`, use the symmetric odd-integer ladder `[-3, -1, 1, 3]` (or normalized `[-1.5, -0.5, 0.5, 1.5]` — `[-3, -1, 1, 3]` keeps `Math.round` exact just like `[-1, 0, 1]`, matching `cube_rl/coords.py::ladder(4)`!).
  - Skip strictly interior cubies (`Math.max(|x|, |y|, |z|) < outerCoord`).
  - Generalize `Cubie` sticker assignment to check `initialPos[axis] === ±outerCoord` instead of hardcoded `±1`.
- **Add 4×4 wide moves to `MOVE_DEFS` & `INVERSE_MOVES`**:
  - Outer moves (`U`, `D`, `L`, `R`, `F`, `B`, plus `'`, `2`) target `layers: [outerCoord]` (or `[-outerCoord]`).
  - Wide moves (`Uw`, `Dw`, `Lw`, `Rw`, `Fw`, `Bw`, plus `'`, `2`) target `layers: [outerCoord, innerCoord]` (two layers).
  - Update `CubeState.getCubiesForMove(moveDef)` to match `layers.includes(Math.round(c.position[axis]))`.
- **Golden verification**:
  - Verify `getFacelets()` on `size = 4` after sequences of outer + wide moves matches `cube_rl/tests/fixtures/capture_js_facelets.mjs` / `cube_rl.moves` (`cube_rl/tests/test_js_golden.py`).

### 3. Renderers: 3D & 2D Support for 4×4 (`src/graphics/rubiksRenderer.js`, `src/graphics/net2dRenderer.js`)
- **3D Renderer (`rubiksRenderer.js`)**:
  - Scale cubie geometry/spacing from `coords` (`[-3, -1, 1, 3]` scaled to the same visual cube footprint as 3×3) so camera distance and controls stay consistent.
  - Ensure animated move pivots select all cubies returned by `cubeState.getCubiesForMove(moveDef)` so wide turns (`Uw`, `Rw'`, etc.) animate both layers smoothly.
- **2D Net Renderer (`net2dRenderer.js`)**:
  - Ensure `draw()` uses `this.cubeState.size` (`4×4` grid per face) and reads `getFacelets()` in the exact row-major order expected by `cube_rl/coords.py`.

### 4. UI & Staged Playback (`index.html`, `src/main.js`, `src/engine/aiClient.js`)
- **Size Toggle (`index.html`, `src/main.js`)**:
  - Add `<button class="mod-btn" data-size="4">4×4</button>` to `#size-toggle`.
  - Add wide-move buttons (e.g. `Uw`, `Dw`, `Lw`, `Rw`, `Fw`, `Bw` or a `Wide` modifier toggle alongside `'` and `2`) when `size === 4`.
  - Update `scramble()` for `size === 4` to sample from all 36 moves (outer + wide) with non-redundant consecutive faces.
- **Stage-Aware Solve Card (`index.html`, `src/main.js`)**:
  - When `size === 4`, clicking **Solve with AI** sends the 96-sticker state to `/api/solve`.
  - Display the solution grouped by stage (`Centers (X moves)`, `Edges (Y moves)`, `Parity (Z moves)`, `Finish (W moves)`) with colour-coded stage badges or section headers, plus per-stage move counts and timings.
  - Clicking **Play** (or stepping Next/Prev) animates through the full move sequence and highlights which stage is currently playing.

---

## Verification Plan
1. **Python unit/API tests**: Add `cube_rl/tests/test_server_4x4.py` testing `/api/solve` on 4×4 scrambles (both solved and scrambled states, verifying `stages` response and move replay in `CubeEngine(4)`).
2. **JS golden test**: Extend `cube_rl/tests/test_js_golden.py` (or `capture_js_facelets.mjs`) to verify 4×4 JS `CubeState` + wide moves match `cube_rl.moves` sticker-for-sticker.
3. **End-to-end manual check**: Start `python server.py` and `npm run dev`, switch to `4×4`, scramble, click **Solve with AI**, and step/play through all 4 stages in the 3D & 2D views.

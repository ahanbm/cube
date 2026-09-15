# 3D Rubik's Cube Visualizer & Simulator

A high-performance, visually stunning 3D Rubik's Cube visualizer and simulator. The application allows users to inspect the cube from any angle, execute slice and face turns via mouse drag, buttons, or keyboard shortcuts, view an unfolded 2D net, generate standard scrambles, and solve the cube step-by-step.

## Key Features

1. **Photorealistic 3D Cube (Three.js)**:
   - 26 outer cubies + core with bevelled edges and realistic sticker textures (White, Yellow, Green, Blue, Red, Orange).
   - Studio lighting with soft ambient lighting, directional key lights, and dynamic shadows.
   - Free camera orbit (OrbitControls) to inspect all sides, plus instant camera perspective presets (Front, Back, Left, Right, Top, Bottom, Isometric).
   - Direct click-and-drag on cubies to turn faces interactively in 3D space.

2. **Complete Rubik's Simulation Engine**:
   - Full standard Singmaster notation:
     - Outer faces: `U`, `U'`, `U2`, `D`, `D'`, `D2`, `L`, `L'`, `L2`, `R`, `R'`, `R2`, `F`, `F'`, `F2`, `B`, `B'`, `B2`
     - Middle slices: `M`, `M'`, `E`, `E'`, `S`, `S'`
     - Whole cube rotations: `x`, `x'`, `y`, `y'`, `z`, `z'`
   - Smooth animated rotations with easing, configurable animation speed (from instant to slow-motion).
   - Action queue ensuring rapid input sequences never corrupt or desynchronize cube state.

3. **Solver & Assistant**:
   - Automated solver algorithm (computes solution to return cube to solved state).
   - Step-by-step playback with play/pause, next move, and previous move controls.
   - Move history log with undo/redo and exportable algorithm notation.

4. **Speedcubing & Practice Tools**:
   - WCA-compliant scramble generator (20-25 moves, preventing redundant cancellations).
   - Integrated Speedcubing Timer with 15s WCA inspection countdown, spacebar trigger, and TPS (turns per second) counter.
   - Live 2D Unfolded Net View (mini-map showing all 6 faces simultaneously).
   - Procedural tactile mechanical click sound effects generated via Web Audio API.
   - Celebration particles / victory animation upon solving.

5. **UI & Aesthetics**:
   - Sleek dark glassmorphism interface with backdrop blur, polished neon accents, and clean modern typography.
   - Customizable sticker themes (Classic WCA, Neon Cyberpunk, Pastel, Monochrome).
   - Full keyboard shortcuts modal with speedcubing key bindings.

## Proposed Changes

### Core Project Setup

#### [NEW] [package.json](file:///Users/ahan/Downloads/Docs/GitHub_Repos/cube/package.json)
- Set up Vite with Three.js and canvas-confetti.

#### [NEW] [vite.config.js](file:///Users/ahan/Downloads/Docs/GitHub_Repos/cube/vite.config.js)
- Vite development server configuration.

#### [NEW] [index.html](file:///Users/ahan/Downloads/Docs/GitHub_Repos/cube/index.html)
- Main HTML structure with 3D canvas container, HUD overlays, controls panel, 2D net canvas, timer display, and modal dialogs.

---

### Styling & Design System

#### [NEW] [src/styles/main.css](file:///Users/ahan/Downloads/Docs/GitHub_Repos/cube/src/styles/main.css)
- Premium dark theme design tokens, glassmorphic floating control decks, responsive layout, micro-animations, and typography.

---

### Rubik's Cube Engine & Logic

#### [NEW] [src/engine/constants.js](file:///Users/ahan/Downloads/Docs/GitHub_Repos/cube/src/engine/constants.js)
- Face definitions, color palettes (Classic, Neon, Pastel), rotation axes, and Singmaster move mappings.

#### [NEW] [src/engine/cubeState.js](file:///Users/ahan/Downloads/Docs/GitHub_Repos/cube/src/engine/cubeState.js)
- Mathematical state representation of the 3x3x3 cube, tracking cubie coordinates, orientation quaternions, and face colors.
- Validation, solved-state detection, and move history stack.

#### [NEW] [src/engine/solver.js](file:///Users/ahan/Downloads/Docs/GitHub_Repos/cube/src/engine/solver.js)
- Cube solver implementation providing verified solution sequences to transition any scramble to solved state.

#### [NEW] [src/engine/scrambler.js](file:///Users/ahan/Downloads/Docs/GitHub_Repos/cube/src/engine/scrambler.js)
- WCA-standard scramble generator producing random 20-25 move sequences with adjacent-face deduplication.

---

### 3D Visualization & Interaction

#### [NEW] [src/graphics/rubiksRenderer.js](file:///Users/ahan/Downloads/Docs/GitHub_Repos/cube/src/graphics/rubiksRenderer.js)
- Three.js scene, camera, lighting (studio key + fill + ambient + ground shadow), and rendering loop.
- Construction of 27 rounded cubies with separate sticker meshes and dark inner cores.
- Smooth rotation animation system using quaternion slerp / matrix pivot transformations.
- Raycasting and 3D face drag gesture handler (converts mouse/touch drag vector into face rotation).
- Camera view orientation transitions (smooth camera interpolation to Front, Right, Top, etc.).

#### [NEW] [src/graphics/net2dRenderer.js](file:///Users/ahan/Downloads/Docs/GitHub_Repos/cube/src/graphics/net2dRenderer.js)
- Real-time 2D unfolded cross net renderer showing all 6 faces (U, L, F, R, B, D).

#### [NEW] [src/audio/soundEffects.js](file:///Users/ahan/Downloads/Docs/GitHub_Repos/cube/src/audio/soundEffects.js)
- Web Audio API procedural sound synthesizer for realistic plastic cube clicks, turns, and victory fanfare.

---

### Application Orchestration

#### [NEW] [src/main.js](file:///Users/ahan/Downloads/Docs/GitHub_Repos/cube/src/main.js)
- Main application entry point wiring UI buttons, keyboard events, timer state, move queue, solver controller, and settings.

## Verification Plan

### Automated Tests & Lint
- Run Vite build (`npm run build`) to verify bundle integrity, zero syntax errors, and clean imports.

### Manual Verification in Browser (via Browser Subagent)
- Launch Vite dev server (`npm run dev`).
- Open browser to test:
  1. 3D orbit camera controls and preset face view buttons.
  2. Notation buttons (U, D, L, R, F, B, and prime / double variants).
  3. Interactive 3D mouse drag on cube faces to confirm intuitive direct turning.
  4. Scramble button generates valid scramble and updates cube state.
  5. Solver button computes solution and successfully restores cube to solved state.
  6. 2D Net updates synchronously with 3D model.
  7. Speedcubing timer responds to spacebar / touch.
  8. Keyboard shortcuts modal and responsiveness.

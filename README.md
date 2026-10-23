# 3D Rubik's Cube Visualizer & Simulator

A high-performance, interactive 3D Rubik's Cube visualizer, simulator, and learning assistant built with **Three.js**, **modern JavaScript (ES modules)**, and **Vanilla CSS**.

---

## 🎥 Interactive Demo

The simulator was verified in the browser. Here is the complete interactive session recording:

![3D Rubik's Cube Simulator Demo](./assets/demo.webp)

---

## ✨ Features Implemented

### 1. 3D Cube Visualizer (Three.js)
- **Photorealistic Models**: 26 outer cubies with beveled chamfers, dark matte core body, and glossy vinyl face stickers.
- **Studio Lighting**: Key, fill, and rim directional lights combined with ambient occlusion and a soft contact shadow disk.
- **Camera Presets & Free Orbit**: Damped orbit controls allowing free 360° inspection from any angle, plus quick-snap buttons for **Front**, **Top**, **Right**, **Left**, **Bottom**, **Back**, and **Isometric 3D**.
- **Interactive 3D Face Drag**: Click and drag directly on any cube face to intuitively rotate layers in 3D space.

![Initial 3D View](./assets/cube_initial.png)

### 2. Complete Singmaster Notation & Slice Simulator
- Full support for face turns: `U`, `D`, `L`, `R`, `F`, `B`
- Modifier toggles: Clockwise, Counter-clockwise (`'`), and Half-turns (`2`)
- Middle slices: `M` (middle), `E` (equator), `S` (standing)
- Whole cube rotations: `x`, `y`, `z`
- Animation queue ensuring rapid inputs or algorithms never corrupt state.
- Variable animation speed slider (from instant up to slow-motion).

![Cube After Face Turns](./assets/cube_moves.png)

### 3. WCA-Style Scramble Generator & 2D Unfolded Net
- **Random Scrambler**: Generates 21-move random WCA scrambles with redundant cancellation avoidance (e.g. avoiding consecutive duplicate turns or opposing face redundancies).
- **Synchronized 2D Net View**: Live unfolded cross view (`U`, `L`, `F`, `R`, `B`, `D`) updating in real-time. Clicking any face on the 2D net immediately orients the 3D camera to face that side.

![Scrambled State with 2D Net View](./assets/cube_scrambled.png)

### 4. Step-by-Step Solution Assistant
- **Algorithmic Solver**: Derives simplified solution sequences from any scramble state using algebraic group reduction (canceling opposite face pairs and combining moves).
- **Interactive Playback**: Step forward (`Next ▶`), Step backward (`◀ Prev`), or Auto-play (`▶ Play`) with a live progress bar.
- **Phase Descriptions**: Educational step breakdowns (**Bottom Cross**, **Layer Alignment**, **OLL**, **PLL**).
- **Celebration**: Solved chime and celebratory confetti upon reaching the solved state!

![Solution Assistant Playing Solution](./assets/solution_assistant.png)

### 5. Color Themes & Shortcuts

Switch seamlessly between different color themes and view the full interactive shortcuts reference:

| Cyberpunk Neon | Soft Pastel |
|:---:|:---:|
| ![Cyberpunk Neon Theme](./assets/theme_neon.png) | ![Soft Pastel Theme](./assets/theme_pastel.png) |

| Solved State Celebration | Keyboard Shortcuts |
|:---:|:---:|
| ![Solved State Celebration](./assets/cube_solved.png) | ![Keyboard Shortcuts Dialog](./assets/shortcuts_modal.png) |

---

## ⌨️ Keyboard Controls Reference

| Key | Action |
|---|---|
| `U`, `D`, `L`, `R`, `F`, `B` | Rotate face clockwise |
| `Shift` + `[U/D/L/R/F/B]` | Rotate face counter-clockwise (`'`) |
| `M`, `E`, `S` | Rotate middle slices |
| `X`, `Y`, `Z` | Rotate entire cube |
| `Space` | Start / Stop Speedcubing Timer (with 15s WCA inspection) |
| `Ctrl + Z` / `Cmd + Z` | Undo last move |
| `1` – `7` | Camera presets: Front, Top, Right, Left, Bottom, Back, Isometric |
| `Esc` | Close dialogs and solver assistant |

---

## 🚀 Running the Application Locally

The dev server is active:
```bash
# Start local development server
npm run dev

# Or build for production
npm run build
```
Access the simulator in your browser at `http://localhost:3000/`.

### 2×2 solver

Choose **2×2**, then **Solve** asks the Python solver (Batch Weighted A* with the
trained 2×2 network) for a solution and shows its moves and search time; **Play
Solution** animates it. Run the solver next to `npm run dev`, from the repo root,
with the checkpoint at `runs/2x2-rel08/checkpoint.pt`:
```bash
python -m cube_rl.serve
```

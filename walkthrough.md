# 3D Rubik's Cube Visualizer & Simulator

A high-performance, interactive 3D Rubik's Cube visualizer, simulator, and learning assistant built with **Three.js**, **modern JavaScript (ES modules)**, and **Vanilla CSS**.

---

## 🎥 Interactive Demo

The simulator was verified in the browser. Here is the complete interactive session recording:

![3D Rubik's Cube Simulator Demo](/Users/ahan/.gemini/antigravity-ide/brain/7d4c9252-56ee-414e-854f-3d83ffc5850e/cube_simulator_demo_1789494018272.webp)

---

## ✨ Features Implemented

### 1. 3D Cube Visualizer (Three.js)
- **Photorealistic Models**: 26 outer cubies with beveled chamfers, dark matte core body, and glossy vinyl face stickers.
- **Studio Lighting**: Key, fill, and rim directional lights combined with ambient occlusion and a soft contact shadow disk.
- **Camera Presets & Free Orbit**: Damped orbit controls allowing free 360° inspection from any angle, plus quick-snap buttons for **Front**, **Top**, **Right**, **Left**, **Bottom**, **Back**, and **Isometric 3D**.
- **Interactive 3D Face Drag**: Click and drag directly on any cube face to intuitively rotate layers in 3D space.

![Initial 3D View](/Users/ahan/.gemini/antigravity-ide/brain/7d4c9252-56ee-414e-854f-3d83ffc5850e/initial_cube_view_1789494031243.png)

### 2. Complete Singmaster Notation & Slice Simulator
- Full support for face turns: `U`, `D`, `L`, `R`, `F`, `B`
- Modifier toggles: Clockwise, Counter-clockwise (`'`), and Half-turns (`2`)
- Middle slices: `M` (middle), `E` (equator), `S` (standing)
- Whole cube rotations: `x`, `y`, `z`
- Animation queue ensuring rapid inputs or algorithms never corrupt state.
- Variable animation speed slider (from instant up to slow-motion).

![Cube After Face Turns](/Users/ahan/.gemini/antigravity-ide/brain/7d4c9252-56ee-414e-854f-3d83ffc5850e/moves_r_u_rp_up_1789494111725.png)

### 3. WCA-Style Scramble Generator & 2D Unfolded Net
- **Random Scrambler**: Generates 21-move random WCA scrambles with redundant cancellation avoidance (e.g. avoiding consecutive duplicate turns or opposing face redundancies).
- **Synchronized 2D Net View**: Live unfolded cross view (`U`, `L`, `F`, `R`, `B`, `D`) updating in real-time. Clicking any face on the 2D net immediately orients the 3D camera to face that side.

![Scrambled State with 2D Net View](/Users/ahan/.gemini/antigravity-ide/brain/7d4c9252-56ee-414e-854f-3d83ffc5850e/cube_scrambled_1789494136338.png)

### 4. Step-by-Step Solution Assistant
- **Algorithmic Solver**: Derives simplified solution sequences from any scramble state using algebraic group reduction (canceling opposite face pairs and combining moves).
- **Interactive Playback**: Step forward (`Next ▶`), Step backward (`◀ Prev`), or Auto-play (`▶ Play`) with a live progress bar.
- **Phase Descriptions**: Educational step breakdowns (**Bottom Cross**, **Layer Alignment**, **OLL**, **PLL**).
- **Celebration**: Solved chime and celebratory confetti upon reaching the solved state!

![Solution Assistant Playing Solution](/Users/ahan/.gemini/antigravity-ide/brain/7d4c9252-56ee-414e-854f-3d83ffc5850e/solution_playing_1789494189208.png)

### 5. Color Themes & Audio Synthesis
- **Theme Palette Cycling**: Switch between **Classic WCA**, **Cyberpunk Neon**, and **Soft Pastel**. Both the 3D model and the 2D net update instantly.
- **Procedural Audio Effects**: Web Audio API synthesis for mechanical clicks, slice whooshes, and victory chimes (no external audio assets required).

````carousel
![Cyberpunk Neon Theme](/Users/ahan/.gemini/antigravity-ide/brain/7d4c9252-56ee-414e-854f-3d83ffc5850e/theme_neon_1789494218994.png)
<!-- slide -->
![Soft Pastel Theme](/Users/ahan/.gemini/antigravity-ide/brain/7d4c9252-56ee-414e-854f-3d83ffc5850e/theme_pastel_1789494230754.png)
<!-- slide -->
![Keyboard Shortcuts Dialog](/Users/ahan/.gemini/antigravity-ide/brain/7d4c9252-56ee-414e-854f-3d83ffc5850e/shortcuts_modal_1789494249464.png)
````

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

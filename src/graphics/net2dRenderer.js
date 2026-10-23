import { COLOR_THEMES } from '../engine/constants.js';

/**
 * Renders an unfolded 2D representation of the cube (3x3 or 2x2)
 * Layout:
 *        [ U ]
 *  [ L ] [ F ] [ R ] [ B ]
 *        [ D ]
 */
export class Net2DRenderer {
  constructor(canvas, cubeState, getThemeCallback) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.cubeState = cubeState;
    this.getTheme = getThemeCallback;
    this.onFaceClick = null; // Callback for when a user clicks a face on the net

    this.initEvents();
  }

  initEvents() {
    this.canvas.addEventListener('click', (e) => {
      if (!this.onFaceClick) return;
      const rect = this.canvas.getBoundingClientRect();
      const x = (e.clientX - rect.left) * (this.canvas.width / rect.width);
      const y = (e.clientY - rect.top) * (this.canvas.height / rect.height);
      const face = this.getFaceAtCoord(x, y);
      if (face) {
        this.onFaceClick(face);
      }
    });
  }

  getFacePositions() {
    const w = this.canvas.width;
    const h = this.canvas.height;
    const faceSize = Math.min(w / 4.2, h / 3.2);
    const offsetX = (w - faceSize * 4) / 2;
    const offsetY = (h - faceSize * 3) / 2;

    return {
      faceSize,
      U: { x: offsetX + faceSize * 1, y: offsetY + faceSize * 0 },
      L: { x: offsetX + faceSize * 0, y: offsetY + faceSize * 1 },
      F: { x: offsetX + faceSize * 1, y: offsetY + faceSize * 1 },
      R: { x: offsetX + faceSize * 2, y: offsetY + faceSize * 1 },
      B: { x: offsetX + faceSize * 3, y: offsetY + faceSize * 1 },
      D: { x: offsetX + faceSize * 1, y: offsetY + faceSize * 2 }
    };
  }

  getFaceAtCoord(x, y) {
    const layout = this.getFacePositions();
    const { faceSize } = layout;
    for (const face of ['U', 'L', 'F', 'R', 'B', 'D']) {
      const pos = layout[face];
      if (
        x >= pos.x &&
        x <= pos.x + faceSize &&
        y >= pos.y &&
        y <= pos.y + faceSize
      ) {
        return face;
      }
    }
    return null;
  }

  render() {
    const { width, height } = this.canvas;
    this.ctx.clearRect(0, 0, width, height);

    const theme = this.getTheme();
    const facelets = this.cubeState.getFacelets();
    const layout = this.getFacePositions();
    const { faceSize } = layout;

    const n = this.cubeState.size;
    const stickerSize = (faceSize - 8) / n;
    const gap = 2;

    const faces = ['U', 'L', 'F', 'R', 'B', 'D'];

    faces.forEach(faceKey => {
      const pos = layout[faceKey];
      const stickers = facelets[faceKey];

      // Draw face container background
      this.ctx.fillStyle = '#111318';
      this.drawRoundedRect(
        this.ctx,
        pos.x + 1,
        pos.y + 1,
        faceSize - 2,
        faceSize - 2,
        6
      );
      this.ctx.fill();

      // Draw face label watermark
      this.ctx.fillStyle = 'rgba(255, 255, 255, 0.15)';
      this.ctx.font = 'bold 12px Inter, system-ui, sans-serif';
      this.ctx.textAlign = 'center';
      this.ctx.textBaseline = 'middle';
      this.ctx.fillText(faceKey, pos.x + faceSize / 2, pos.y + faceSize / 2);

      // Draw n x n stickers
      for (let row = 0; row < n; row++) {
        for (let col = 0; col < n; col++) {
          const idx = row * n + col;
          const colorName = stickers[idx];
          const colorHex = theme[colorName] || 0x888888;
          const sx = pos.x + 4 + col * stickerSize + (col > 0 ? gap : 0);
          const sy = pos.y + 4 + row * stickerSize + (row > 0 ? gap : 0);

          this.ctx.fillStyle = '#' + colorHex.toString(16).padStart(6, '0');
          this.drawRoundedRect(
            this.ctx,
            sx,
            sy,
            stickerSize - gap,
            stickerSize - gap,
            3
          );
          this.ctx.fill();
        }
      }
    });
  }

  drawRoundedRect(ctx, x, y, width, height, radius) {
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.lineTo(x + width - radius, y);
    ctx.quadraticCurveTo(x + width, y, x + width, y + radius);
    ctx.lineTo(x + width, y + height - radius);
    ctx.quadraticCurveTo(x + width, y + height, x + width - radius, y + height);
    ctx.lineTo(x + radius, y + height);
    ctx.quadraticCurveTo(x, y + height, x, y + height - radius);
    ctx.lineTo(x, y + radius);
    ctx.quadraticCurveTo(x, y, x + radius, y);
    ctx.closePath();
  }
}

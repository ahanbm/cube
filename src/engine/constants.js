export const FACES = {
  U: 'U', // Up
  D: 'D', // Down
  L: 'L', // Left
  R: 'R', // Right
  F: 'F', // Front
  B: 'B'  // Back
};

export const COLOR_THEMES = {
  classic: {
    name: 'Classic WCA',
    U: 0xffffff, // White
    D: 0xffd500, // Yellow
    L: 0xff5800, // Orange
    R: 0xb71234, // Red
    F: 0x009b48, // Green
    B: 0x0046ad, // Blue
    body: 0x18181b, // Dark charcoal plastic
    stickerBorder: 0x09090b
  },
  neon: {
    name: 'Cyberpunk Neon',
    U: 0xffffff,
    D: 0xfff01f, // Electric Yellow
    L: 0xff6600, // Neon Orange
    R: 0xff0055, // Hot Pink/Red
    F: 0x00ff88, // Neon Mint
    B: 0x00d4ff, // Cyan Blue
    body: 0x0a0a0f,
    stickerBorder: 0x030712
  },
  pastel: {
    name: 'Soft Pastel',
    U: 0xf8fafc,
    D: 0xfef08a,
    L: 0xfdba74,
    R: 0xfca5a5,
    F: 0x86efac,
    B: 0x93c5fd,
    body: 0x27272a,
    stickerBorder: 0x18181b
  }
};

export const DEFAULT_THEME = 'classic';

// Face Normal Vectors
export const FACE_NORMALS = {
  U: { x: 0, y: 1, z: 0 },
  D: { x: 0, y: -1, z: 0 },
  L: { x: -1, y: 0, z: 0 },
  R: { x: 1, y: 0, z: 0 },
  F: { x: 0, y: 0, z: 1 },
  B: { x: 0, y: 0, z: -1 }
};

// Rotation specification for every Singmaster move
// axis: 'x' | 'y' | 'z'
// layer: slice coordinate (-1, 0, 1) or array if multi-layer
// angle: radians (clockwise looking along negative direction of axis, right-hand rule)
export const MOVE_DEFS = {
  // Up layer (y = 1)
  'U':  { axis: 'y', layer: 1, angle: -Math.PI / 2 },
  "U'": { axis: 'y', layer: 1, angle:  Math.PI / 2 },
  'U2': { axis: 'y', layer: 1, angle: -Math.PI },

  // Down layer (y = -1)
  'D':  { axis: 'y', layer: -1, angle:  Math.PI / 2 },
  "D'": { axis: 'y', layer: -1, angle: -Math.PI / 2 },
  'D2': { axis: 'y', layer: -1, angle:  Math.PI },

  // Left layer (x = -1)
  'L':  { axis: 'x', layer: -1, angle:  Math.PI / 2 },
  "L'": { axis: 'x', layer: -1, angle: -Math.PI / 2 },
  'L2': { axis: 'x', layer: -1, angle:  Math.PI },

  // Right layer (x = 1)
  'R':  { axis: 'x', layer: 1, angle: -Math.PI / 2 },
  "R'": { axis: 'x', layer: 1, angle:  Math.PI / 2 },
  'R2': { axis: 'x', layer: 1, angle: -Math.PI },

  // Front layer (z = 1)
  'F':  { axis: 'z', layer: 1, angle: -Math.PI / 2 },
  "F'": { axis: 'z', layer: 1, angle:  Math.PI / 2 },
  'F2': { axis: 'z', layer: 1, angle: -Math.PI },

  // Back layer (z = -1)
  'B':  { axis: 'z', layer: -1, angle:  Math.PI / 2 },
  "B'": { axis: 'z', layer: -1, angle: -Math.PI / 2 },
  'B2': { axis: 'z', layer: -1, angle:  Math.PI },

  // 4x4 Wide moves (outer + adjacent inner layer)
  'Uw':  { axis: 'y', layer:  1, wide: true, angle: -Math.PI / 2 },
  "Uw'": { axis: 'y', layer:  1, wide: true, angle:  Math.PI / 2 },
  'Uw2': { axis: 'y', layer:  1, wide: true, angle: -Math.PI },

  'Dw':  { axis: 'y', layer: -1, wide: true, angle:  Math.PI / 2 },
  "Dw'": { axis: 'y', layer: -1, wide: true, angle: -Math.PI / 2 },
  'Dw2': { axis: 'y', layer: -1, wide: true, angle:  Math.PI },

  'Lw':  { axis: 'x', layer: -1, wide: true, angle:  Math.PI / 2 },
  "Lw'": { axis: 'x', layer: -1, wide: true, angle: -Math.PI / 2 },
  'Lw2': { axis: 'x', layer: -1, wide: true, angle:  Math.PI },

  'Rw':  { axis: 'x', layer:  1, wide: true, angle: -Math.PI / 2 },
  "Rw'": { axis: 'x', layer:  1, wide: true, angle:  Math.PI / 2 },
  'Rw2': { axis: 'x', layer:  1, wide: true, angle: -Math.PI },

  'Fw':  { axis: 'z', layer:  1, wide: true, angle: -Math.PI / 2 },
  "Fw'": { axis: 'z', layer:  1, wide: true, angle:  Math.PI / 2 },
  'Fw2': { axis: 'z', layer:  1, wide: true, angle: -Math.PI },

  'Bw':  { axis: 'z', layer: -1, wide: true, angle:  Math.PI / 2 },
  "Bw'": { axis: 'z', layer: -1, wide: true, angle: -Math.PI / 2 },
  'Bw2': { axis: 'z', layer: -1, wide: true, angle:  Math.PI },

  // Middle Slice M (between L and R, follows L direction)
  'M':  { axis: 'x', layer: 0, angle:  Math.PI / 2 },
  "M'": { axis: 'x', layer: 0, angle: -Math.PI / 2 },
  'M2': { axis: 'x', layer: 0, angle:  Math.PI },

  // Equator Slice E (between U and D, follows D direction)
  'E':  { axis: 'y', layer: 0, angle:  Math.PI / 2 },
  "E'": { axis: 'y', layer: 0, angle: -Math.PI / 2 },
  'E2': { axis: 'y', layer: 0, angle:  Math.PI },

  // Standing Slice S (between F and B, follows F direction)
  'S':  { axis: 'z', layer: 0, angle: -Math.PI / 2 },
  "S'": { axis: 'z', layer: 0, angle:  Math.PI / 2 },
  'S2': { axis: 'z', layer: 0, angle: -Math.PI },

  // Whole cube rotations
  'x':  { axis: 'x', layer: null, angle: -Math.PI / 2 },
  "x'": { axis: 'x', layer: null, angle:  Math.PI / 2 },
  'x2': { axis: 'x', layer: null, angle: -Math.PI },

  'y':  { axis: 'y', layer: null, angle: -Math.PI / 2 },
  "y'": { axis: 'y', layer: null, angle:  Math.PI / 2 },
  'y2': { axis: 'y', layer: null, angle: -Math.PI },

  'z':  { axis: 'z', layer: null, angle: -Math.PI / 2 },
  "z'": { axis: 'z', layer: null, angle:  Math.PI / 2 },
  'z2': { axis: 'z', layer: null, angle: -Math.PI }
};

export const OPPOSITE_FACES = {
  U: 'D',
  D: 'U',
  L: 'R',
  R: 'L',
  F: 'B',
  B: 'F'
};

export const INVERSE_MOVES = {
  'U': "U'", "U'": 'U', 'U2': 'U2',
  'D': "D'", "D'": 'D', 'D2': 'D2',
  'L': "L'", "L'": 'L', 'L2': 'L2',
  'R': "R'", "R'": 'R', 'R2': 'R2',
  'F': "F'", "F'": 'F', 'F2': 'F2',
  'B': "B'", "B'": 'B', 'B2': 'B2',
  'Uw': "Uw'", "Uw'": 'Uw', 'Uw2': 'Uw2',
  'Dw': "Dw'", "Dw'": 'Dw', 'Dw2': 'Dw2',
  'Lw': "Lw'", "Lw'": 'Lw', 'Lw2': 'Lw2',
  'Rw': "Rw'", "Rw'": 'Rw', 'Rw2': 'Rw2',
  'Fw': "Fw'", "Fw'": 'Fw', 'Fw2': 'Fw2',
  'Bw': "Bw'", "Bw'": 'Bw', 'Bw2': 'Bw2',
  'M': "M'", "M'": 'M', 'M2': 'M2',
  'E': "E'", "E'": 'E', 'E2': 'E2',
  'S': "S'", "S'": 'S', 'S2': 'S2',
  'x': "x'", "x'": 'x', 'x2': 'x2',
  'y': "y'", "y'": 'y', 'y2': 'y2',
  'z': "z'", "z'": 'z', 'z2': 'z2'
};

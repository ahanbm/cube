/**
 * Client for the AI Rubik's Cube Solver REST backend.
 */

const FACE_ORDER = ['U', 'D', 'L', 'R', 'F', 'B'];

const FACE_TO_ID = {
  U: 0,
  D: 1,
  L: 2,
  R: 3,
  F: 4,
  B: 5
};

/**
 * Converts CubeState facelet structure to 54-integer color array (0-5)
 * matching cube_rl/coords.py exactly.
 */
export function stateToFaceletArray(cubeState) {
  const facelets = cubeState.getFacelets();
  const arr = [];
  for (const face of FACE_ORDER) {
    const stickers = facelets[face] || [];
    for (const color of stickers) {
      const colorId = FACE_TO_ID[color] !== undefined ? FACE_TO_ID[color] : FACE_TO_ID[face];
      arr.push(colorId);
    }
  }
  return arr;
}

export class AiSolverClient {
  constructor(baseUrl = '') {
    // If baseUrl is empty, uses relative paths which get proxied by Vite (/api/...)
    // Fallback directly to port 5001 if needed
    this.baseUrl = baseUrl;
    this.isOnline = false;
    this.serverMetadata = null;
  }

  async checkStatus() {
    try {
      const res = await fetch(`${this.baseUrl}/api/status`, {
        method: 'GET',
        headers: { 'Accept': 'application/json' }
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      this.isOnline = data.status === 'online';
      this.serverMetadata = data;
      return { online: true, data };
    } catch (err) {
      // Try direct fallback to 127.0.0.1:5001 if relative fetch failed
      if (!this.baseUrl) {
        try {
          const res = await fetch('http://127.0.0.1:5001/api/status', {
            method: 'GET',
            headers: { 'Accept': 'application/json' }
          });
          if (res.ok) {
            const data = await res.json();
            this.baseUrl = 'http://127.0.0.1:5001';
            this.isOnline = data.status === 'online';
            this.serverMetadata = data;
            return { online: true, data };
          }
        } catch {
          // Both failed
        }
      }
      this.isOnline = false;
      this.serverMetadata = null;
      return { online: false, error: err.message };
    }
  }

  async solve(cubeState, options = {}) {
    if (cubeState.isSolved()) {
      return {
        success: true,
        moves: [],
        steps: 0,
        method_used: 'already_solved',
        expansions: 0,
        predicted_cost: 0.0,
        time_ms: 0.0
      };
    }

    const facelets = stateToFaceletArray(cubeState);
    const payload = {
      facelets,
      method: options.method || 'auto',
      max_steps: options.max_steps || 35,
      weight: options.weight || 1.2,
      max_expansions: options.max_expansions || 1500
    };

    const endpoint = `${this.baseUrl}/api/solve`;
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (!res.ok) {
      const errorText = await res.text();
      throw new Error(`AI Solve error (${res.status}): ${errorText}`);
    }

    return await res.json();
  }

  async evaluate(cubeState) {
    if (cubeState.isSolved()) {
      return { success: true, predicted_cost: 0.0 };
    }

    const facelets = stateToFaceletArray(cubeState);
    const endpoint = `${this.baseUrl}/api/evaluate`;
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ facelets })
    });

    if (!res.ok) {
      throw new Error(`Evaluation failed (${res.status})`);
    }

    return await res.json();
  }
}

export const aiClient = new AiSolverClient();

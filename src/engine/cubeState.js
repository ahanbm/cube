import * as THREE from 'three';
import { MOVE_DEFS, FACES, INVERSE_MOVES } from './constants.js';

/**
 * Representation of a single cubie
 */
export class Cubie {
  constructor(id, initialPos, outer = 1) {
    this.id = id;
    this.initialPos = new THREE.Vector3().copy(initialPos);
    this.position = new THREE.Vector3().copy(initialPos);
    this.quaternion = new THREE.Quaternion(); // Identity

    // Sticker assignment based on initial position:
    // normal -> original face string ('U', 'D', 'L', 'R', 'F', 'B')
    this.stickers = {};
    if (initialPos.y === outer)  this.stickers['U'] = new THREE.Vector3(0, 1, 0);
    if (initialPos.y === -outer) this.stickers['D'] = new THREE.Vector3(0, -1, 0);
    if (initialPos.x === -outer) this.stickers['L'] = new THREE.Vector3(-1, 0, 0);
    if (initialPos.x === outer)  this.stickers['R'] = new THREE.Vector3(1, 0, 0);
    if (initialPos.z === outer)  this.stickers['F'] = new THREE.Vector3(0, 0, 1);
    if (initialPos.z === -outer) this.stickers['B'] = new THREE.Vector3(0, 0, -1);
  }

  reset() {
    this.position.copy(this.initialPos);
    this.quaternion.identity();
  }

  // Rotate cubie around an axis by angle radians
  rotate(axisVec, angle) {
    const rotQ = new THREE.Quaternion().setFromAxisAngle(axisVec, angle);
    // Update position
    this.position.applyQuaternion(rotQ);
    // Round position to handle floating point errors
    this.position.x = Math.round(this.position.x);
    this.position.y = Math.round(this.position.y);
    this.position.z = Math.round(this.position.z);
    // Update orientation
    this.quaternion.premultiply(rotQ);
  }

  // Find which face color is currently pointing in a given world direction
  getColorFacing(worldNormal) {
    let closestFace = null;
    let maxDot = -Infinity;

    for (const [faceName, localNormal] of Object.entries(this.stickers)) {
      // Calculate current world normal of this sticker
      const currentNormal = localNormal.clone().applyQuaternion(this.quaternion);
      const dot = currentNormal.dot(worldNormal);
      if (dot > maxDot) {
        maxDot = dot;
        closestFace = faceName;
      }
    }

    return maxDot > 0.7 ? closestFace : null;
  }
}

/**
 * Full state manager for the Rubik's Cube
 */
export class CubeState {
  constructor(size = 3) {
    this.cubies = [];
    this.history = []; // Array of move notations performed
    this.setSize(size);
  }

  // A 2x2 is a 3x3 without its middle layers: cubies sit only at -1 and 1, so
  // face moves, stickers and facelet order all work unchanged.
  setSize(size) {
    this.size = size;
    if (size === 2) {
      this.coords = [-1, 1];
      this.outerCoord = 1;
    } else if (size === 4) {
      this.coords = [-3, -1, 1, 3];
      this.outerCoord = 3;
    } else {
      this.coords = [-1, 0, 1];
      this.outerCoord = 1;
    }
    this.init();
  }

  init() {
    this.cubies = [];
    let id = 0;
    const outer = this.outerCoord;
    for (const x of this.coords) {
      for (const y of this.coords) {
        for (const z of this.coords) {
          // Skip internal invisible core cubies
          if (Math.abs(x) < outer && Math.abs(y) < outer && Math.abs(z) < outer) continue;
          this.cubies.push(new Cubie(id++, new THREE.Vector3(x, y, z), outer));
        }
      }
    }
    this.history = [];
  }

  reset() {
    this.cubies.forEach(cubie => cubie.reset());
    this.history = [];
  }

  // Get all cubies on a specific layer (or all cubies if layer is null)
  getCubiesForMove(moveDef) {
    const { axis, layer, wide } = moveDef;
    if (layer === null || layer === undefined) {
      return [...this.cubies];
    }
    let targets;
    if (this.size === 4) {
      if (layer === 1) targets = wide ? [3, 1] : [3];
      else if (layer === -1) targets = wide ? [-3, -1] : [-3];
      else targets = [];
    } else {
      targets = [layer];
    }
    return this.cubies.filter(c => targets.includes(Math.round(c.position[axis])));
  }

  // Apply a move notation mathematically to the state
  applyMove(moveNotation, recordHistory = true) {
    const moveDef = MOVE_DEFS[moveNotation];
    if (!moveDef) {
      console.warn(`Unknown move: ${moveNotation}`);
      return false;
    }

    const axisVec = new THREE.Vector3(
      moveDef.axis === 'x' ? 1 : 0,
      moveDef.axis === 'y' ? 1 : 0,
      moveDef.axis === 'z' ? 1 : 0
    );

    const affected = this.getCubiesForMove(moveDef);
    affected.forEach(c => c.rotate(axisVec, moveDef.angle));

    if (recordHistory) {
      this.history.push(moveNotation);
    }
    return true;
  }

  // Undo last move
  undoMove() {
    if (this.history.length === 0) return null;
    const lastMove = this.history.pop();
    const inverse = INVERSE_MOVES[lastMove];
    if (inverse) {
      this.applyMove(inverse, false);
      return inverse;
    }
    return null;
  }

  // Check if all faces are solved
  isSolved() {
    const faces = this.getFacelets();
    return Object.values(faces).every(stickers => stickers.every(s => s === stickers[0]));
  }

  /**
   * Get the facelet representation: 54 stickers on a 3x3, 24 on a 2x2
   * Returns: { U: [9], D: [9], L: [9], R: [9], F: [9], B: [9] } (or [4] each)
   * Indexed in standard reading order (row-by-row, top-left to bottom-right):
   * U (seen looking down from +Y, +Z is down): row: z = -1, 0, 1; col: x = -1, 0, 1
   * D (seen looking up from -Y, +Z is up):     row: z = 1, 0, -1; col: x = -1, 0, 1
   * F (seen looking from +Z):                 row: y = 1, 0, -1; col: x = -1, 0, 1
   * B (seen looking from -Z):                 row: y = 1, 0, -1; col: x = 1, 0, -1
   * L (seen looking from -X):                 row: y = 1, 0, -1; col: z = -1, 0, 1
   * R (seen looking from +X):                 row: y = 1, 0, -1; col: z = 1, 0, -1
   */
  getFacelets() {
    const facelets = { U: [], D: [], L: [], R: [], F: [], B: [] };
    const up = this.coords;                  // -outer .. outer
    const down = [...this.coords].reverse(); // outer .. -outer
    const o = this.outerCoord;

    const findCubie = (x, y, z) => {
      return this.cubies.find(
        c => Math.round(c.position.x) === x &&
             Math.round(c.position.y) === y &&
             Math.round(c.position.z) === z
      );
    };

    // U face (+Y normal)
    for (const z of up) {
      for (const x of up) {
        const c = findCubie(x, o, z);
        facelets.U.push(c ? c.getColorFacing(new THREE.Vector3(0, 1, 0)) : 'U');
      }
    }

    // D face (-Y normal)
    for (const z of down) {
      for (const x of up) {
        const c = findCubie(x, -o, z);
        facelets.D.push(c ? c.getColorFacing(new THREE.Vector3(0, -1, 0)) : 'D');
      }
    }

    // F face (+Z normal)
    for (const y of down) {
      for (const x of up) {
        const c = findCubie(x, y, o);
        facelets.F.push(c ? c.getColorFacing(new THREE.Vector3(0, 0, 1)) : 'F');
      }
    }

    // B face (-Z normal)
    for (const y of down) {
      for (const x of down) {
        const c = findCubie(x, y, -o);
        facelets.B.push(c ? c.getColorFacing(new THREE.Vector3(0, 0, -1)) : 'B');
      }
    }

    // L face (-X normal)
    for (const y of down) {
      for (const z of up) {
        const c = findCubie(-o, y, z);
        facelets.L.push(c ? c.getColorFacing(new THREE.Vector3(-1, 0, 0)) : 'L');
      }
    }

    // R face (+X normal)
    for (const y of down) {
      for (const z of down) {
        const c = findCubie(o, y, z);
        facelets.R.push(c ? c.getColorFacing(new THREE.Vector3(1, 0, 0)) : 'R');
      }
    }

    return facelets;
  }
}

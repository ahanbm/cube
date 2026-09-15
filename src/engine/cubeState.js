import * as THREE from 'three';
import { MOVE_DEFS, FACES, INVERSE_MOVES } from './constants.js';

/**
 * Representation of a single cubie in the 3x3x3 cube
 */
export class Cubie {
  constructor(id, initialPos) {
    this.id = id;
    this.initialPos = new THREE.Vector3().copy(initialPos);
    this.position = new THREE.Vector3().copy(initialPos);
    this.quaternion = new THREE.Quaternion(); // Identity

    // Sticker assignment based on initial position:
    // normal -> original face string ('U', 'D', 'L', 'R', 'F', 'B')
    this.stickers = {};
    if (initialPos.y === 1)  this.stickers['U'] = new THREE.Vector3(0, 1, 0);
    if (initialPos.y === -1) this.stickers['D'] = new THREE.Vector3(0, -1, 0);
    if (initialPos.x === -1) this.stickers['L'] = new THREE.Vector3(-1, 0, 0);
    if (initialPos.x === 1)  this.stickers['R'] = new THREE.Vector3(1, 0, 0);
    if (initialPos.z === 1)  this.stickers['F'] = new THREE.Vector3(0, 0, 1);
    if (initialPos.z === -1) this.stickers['B'] = new THREE.Vector3(0, 0, -1);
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
  constructor() {
    this.cubies = [];
    this.history = []; // Array of move notations performed
    this.init();
  }

  init() {
    this.cubies = [];
    let id = 0;
    for (let x = -1; x <= 1; x++) {
      for (let y = -1; y <= 1; y++) {
        for (let z = -1; z <= 1; z++) {
          // Skip internal invisible core (0, 0, 0)
          if (x === 0 && y === 0 && z === 0) continue;
          this.cubies.push(new Cubie(id++, new THREE.Vector3(x, y, z)));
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
    const { axis, layer } = moveDef;
    if (layer === null || layer === undefined) {
      return [...this.cubies];
    }
    return this.cubies.filter(c => Math.round(c.position[axis]) === layer);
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
    for (const [face, stickers] of Object.entries(faces)) {
      const centerColor = stickers[4]; // Center sticker
      for (let i = 0; i < 9; i++) {
        if (stickers[i] !== centerColor) {
          return false;
        }
      }
    }
    return true;
  }

  /**
   * Get 54-facelet representation
   * Returns: { U: [9], D: [9], L: [9], R: [9], F: [9], B: [9] }
   * Indexed in standard reading order (row-by-row, top-left to bottom-right):
   * U (seen looking down from +Y, +Z is down): row: z = -1, 0, 1; col: x = -1, 0, 1
   * D (seen looking up from -Y, +Z is up):     row: z = 1, 0, -1; col: x = -1, 0, 1
   * F (seen looking from +Z):                 row: y = 1, 0, -1; col: x = -1, 0, 1
   * B (seen looking from -Z):                 row: y = 1, 0, -1; col: x = 1, 0, -1
   * L (seen looking from -X):                 row: y = 1, 0, -1; col: z = -1, 0, 1
   * R (seen looking from +X):                 row: y = 1, 0, -1; col: z = 1, 0, -1
   */
  getFacelets() {
    const facelets = {
      U: new Array(9).fill(null),
      D: new Array(9).fill(null),
      L: new Array(9).fill(null),
      R: new Array(9).fill(null),
      F: new Array(9).fill(null),
      B: new Array(9).fill(null)
    };

    const findCubie = (x, y, z) => {
      return this.cubies.find(
        c => Math.round(c.position.x) === x &&
             Math.round(c.position.y) === y &&
             Math.round(c.position.z) === z
      );
    };

    // U face (+Y normal)
    let idx = 0;
    for (let z = -1; z <= 1; z++) {
      for (let x = -1; x <= 1; x++) {
        const c = findCubie(x, 1, z);
        facelets.U[idx++] = c ? c.getColorFacing(new THREE.Vector3(0, 1, 0)) : 'U';
      }
    }

    // D face (-Y normal)
    idx = 0;
    for (let z = 1; z >= -1; z--) {
      for (let x = -1; x <= 1; x++) {
        const c = findCubie(x, -1, z);
        facelets.D[idx++] = c ? c.getColorFacing(new THREE.Vector3(0, -1, 0)) : 'D';
      }
    }

    // F face (+Z normal)
    idx = 0;
    for (let y = 1; y >= -1; y--) {
      for (let x = -1; x <= 1; x++) {
        const c = findCubie(x, y, 1);
        facelets.F[idx++] = c ? c.getColorFacing(new THREE.Vector3(0, 0, 1)) : 'F';
      }
    }

    // B face (-Z normal)
    idx = 0;
    for (let y = 1; y >= -1; y--) {
      for (let x = 1; x >= -1; x--) {
        const c = findCubie(x, y, -1);
        facelets.B[idx++] = c ? c.getColorFacing(new THREE.Vector3(0, 0, -1)) : 'B';
      }
    }

    // L face (-X normal)
    idx = 0;
    for (let y = 1; y >= -1; y--) {
      for (let z = -1; z <= 1; z++) {
        const c = findCubie(-1, y, z);
        facelets.L[idx++] = c ? c.getColorFacing(new THREE.Vector3(-1, 0, 0)) : 'L';
      }
    }

    // R face (+X normal)
    idx = 0;
    for (let y = 1; y >= -1; y--) {
      for (let z = 1; z >= -1; z--) {
        const c = findCubie(1, y, z);
        facelets.R[idx++] = c ? c.getColorFacing(new THREE.Vector3(1, 0, 0)) : 'R';
      }
    }

    return facelets;
  }
}

import { OPPOSITE_FACES } from './constants.js';

const AXIS_FACES = ['U', 'D', 'L', 'R', 'F', 'B'];
const WIDE_FACES = ['Uw', 'Dw', 'Lw', 'Rw', 'Fw', 'Bw'];
const SUFFIXES = ['', "'", '2'];

/**
 * Generate a WCA-style pseudo-random scramble
 * @param {number} length Default 21 moves
 * @param {number} size Cube size (2, 3, or 4)
 * @returns {string[]} Array of move strings, e.g. ["R", "U'", "F2", ...]
 */
export function generateScramble(length = 21, size = 3) {
  const pool = size === 4 ? [...AXIS_FACES, ...WIDE_FACES] : AXIS_FACES;
  const scramble = [];
  let lastBase = null;
  let secondLastBase = null;

  for (let i = 0; i < length; i++) {
    const availableFaces = pool.filter(face => {
      const base = face[0];
      if (base === lastBase) return false;
      if (secondLastBase && OPPOSITE_FACES[lastBase] === secondLastBase && base === secondLastBase) {
        return false;
      }
      return true;
    });

    const chosenFace = availableFaces[Math.floor(Math.random() * availableFaces.length)];
    const suffix = SUFFIXES[Math.floor(Math.random() * SUFFIXES.length)];
    scramble.push(chosenFace + suffix);

    secondLastBase = lastBase;
    lastBase = chosenFace[0];
  }

  return scramble;
}

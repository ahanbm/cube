import { OPPOSITE_FACES } from './constants.js';

const AXIS_FACES = ['U', 'D', 'L', 'R', 'F', 'B'];
const SUFFIXES = ['', "'", '2'];

/**
 * Generate a WCA-style pseudo-random scramble
 * @param {number} length Default 21 moves
 * @returns {string[]} Array of move strings, e.g. ["R", "U'", "F2", ...]
 */
export function generateScramble(length = 21) {
  const scramble = [];
  let lastFace = null;
  let secondLastFace = null;

  for (let i = 0; i < length; i++) {
    let availableFaces = AXIS_FACES.filter(face => {
      // Rule 1: Never choose the same face twice in a row
      if (face === lastFace) return false;

      // Rule 2: If the last two moves were on opposing faces (e.g., R and L),
      // do not choose either of those faces again
      if (secondLastFace && OPPOSITE_FACES[lastFace] === secondLastFace) {
        if (face === lastFace || face === secondLastFace) {
          return false;
        }
      }

      return true;
    });

    const chosenFace = availableFaces[Math.floor(Math.random() * availableFaces.length)];
    const suffix = SUFFIXES[Math.floor(Math.random() * SUFFIXES.length)];
    const move = chosenFace + suffix;

    scramble.push(move);
    secondLastFace = lastFace;
    lastFace = chosenFace;
  }

  return scramble;
}

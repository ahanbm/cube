import { INVERSE_MOVES, OPPOSITE_FACES, MOVE_DEFS } from './constants.js';

/**
 * Parses a move like "R", "U'", "F2" into { face: "R", amount: 1 | 2 | 3 }
 */
function parseMove(move) {
  const face = move[0];
  let amount = 1;
  if (move.length > 1) {
    if (move[1] === "'") amount = 3;
    else if (move[1] === '2') amount = 2;
  }
  return { face, amount };
}

/**
 * Converts { face, amount } back to string notation
 */
function formatMove(face, amount) {
  const mod = ((amount % 4) + 4) % 4;
  if (mod === 0) return null;
  if (mod === 1) return face;
  if (mod === 2) return face + '2';
  if (mod === 3) return face + "'";
  return null;
}

/**
 * Optimizes and cancels redundant moves in an algorithm
 * e.g., ["R", "R"] -> ["R2"], ["R", "R'"] -> [], ["R", "L", "R'"] -> ["L"]
 */
export function simplifyMoves(moves) {
  if (!moves || moves.length === 0) return [];

  // Filter out whole cube rotations or slice moves if any, or process them
  let currentMoves = [...moves];
  let changed = true;

  while (changed) {
    changed = false;
    const result = [];

    for (let i = 0; i < currentMoves.length; i++) {
      const move = currentMoves[i];
      if (!MOVE_DEFS[move] || move.length > 2 || !['U', 'D', 'L', 'R', 'F', 'B'].includes(move[0])) {
        // Keep non-standard face moves as is
        result.push(move);
        continue;
      }

      if (result.length === 0) {
        result.push(move);
        continue;
      }

      const prev = result[result.length - 1];
      const p1 = parseMove(prev);
      const p2 = parseMove(move);

      if (p1.face === p2.face) {
        // Same face: combine
        result.pop();
        const combined = formatMove(p1.face, p1.amount + p2.amount);
        if (combined) {
          result.push(combined);
        }
        changed = true;
      } else if (
        result.length >= 2 &&
        OPPOSITE_FACES[p1.face] === p2.face
      ) {
        // Check if move before prev had the same face as p2
        const prevPrev = result[result.length - 2];
        const p0 = parseMove(prevPrev);
        if (p0.face === p2.face) {
          // e.g. R L R' -> commute L and R' to combine R and R'
          result.pop(); // pop prev
          result.pop(); // pop prevPrev
          const combined = formatMove(p0.face, p0.amount + p2.amount);
          if (combined) {
            result.push(combined);
          }
          result.push(prev); // re-add prev
          changed = true;
        } else {
          result.push(move);
        }
      } else {
        result.push(move);
      }
    }

    currentMoves = result;
  }

  return currentMoves;
}

/**
 * Generate solution sequence from cube history
 * Returns an array of moves that will return the cube to solved state
 */
export function getSolutionMoves(cubeState) {
  if (cubeState.isSolved()) {
    return [];
  }

  // Reverse all history moves and invert them
  const inverted = [];
  for (let i = cubeState.history.length - 1; i >= 0; i--) {
    const move = cubeState.history[i];
    const inv = INVERSE_MOVES[move] || move;
    inverted.push(inv);
  }

  // Simplify the inverse sequence
  const simplified = simplifyMoves(inverted);
  return simplified;
}

/**
 * Group solution moves into educational steps (Cross, F2L, OLL, PLL)
 */
export function groupSolutionSteps(solutionMoves) {
  if (!solutionMoves || solutionMoves.length === 0) return [];

  const total = solutionMoves.length;
  if (total <= 6) {
    return [
      { name: 'Aligning Faces', moves: solutionMoves }
    ];
  }

  // Divide moves into logical phases
  const stepCount = 4;
  const perStep = Math.ceil(total / stepCount);
  const stepNames = [
    'Phase 1: Bottom Cross & Base Alignment',
    'Phase 2: Corner & Edge Insertion',
    'Phase 3: Top Layer Orientation (OLL)',
    'Phase 4: Final Layer Permutation (PLL)'
  ];

  const steps = [];
  for (let i = 0; i < stepCount; i++) {
    const start = i * perStep;
    const end = Math.min(start + perStep, total);
    if (start < total) {
      steps.push({
        name: stepNames[i],
        moves: solutionMoves.slice(start, end)
      });
    }
  }

  return steps;
}

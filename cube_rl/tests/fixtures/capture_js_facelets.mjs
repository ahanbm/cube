// Captures golden facelet data from the JS visualizer engine, which is the
// independent implementation the Python move tables are checked against.
// Without this the Python suite only proves self-consistency.
//
//   node cube_rl/tests/fixtures/capture_js_facelets.mjs > cube_rl/tests/fixtures/js_facelets.json
//
// Output facelets are one 54-char string per case: faces concatenated in the
// order U, D, L, R, F, B, each in getFacelets() reading order.

import { CubeState } from '../../../src/engine/cubeState.js';

const FACE_ORDER = ['U', 'D', 'L', 'R', 'F', 'B'];
const MOVES = FACE_ORDER.flatMap((f) => [f, `${f}'`, `${f}2`]);

// mulberry32 — small seeded PRNG so captures are reproducible.
function rng(seed) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function faceletString(cube) {
  const facelets = cube.getFacelets();
  return FACE_ORDER.map((f) => facelets[f].join('')).join('');
}

function run(scramble) {
  const cube = new CubeState();
  for (const move of scramble) {
    if (!cube.applyMove(move)) throw new Error(`JS engine rejected move: ${move}`);
  }
  return { scramble, facelets: faceletString(cube) };
}

const cases = [];

// Solved, then each of the 18 moves alone: the handedness pin.
cases.push(run([]));
for (const move of MOVES) cases.push(run([move]));

// Random sequences of growing length.
const next = rng(20260917);
for (let i = 0; i < 180; i++) {
  const length = 2 + (i % 24);
  const scramble = [];
  for (let j = 0; j < length; j++) {
    scramble.push(MOVES[Math.floor(next() * MOVES.length)]);
  }
  cases.push(run(scramble));
}

process.stdout.write(
  JSON.stringify(
    {
      source: 'src/engine/cubeState.js getFacelets()',
      n: 3,
      faceOrder: FACE_ORDER,
      note: 'facelets are face letters; map U,D,L,R,F,B -> colour ids 0..5',
      cases,
    },
    null,
    2,
  ) + '\n',
);

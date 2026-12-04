/**
 * Real, verified 4x4 staged solves produced by StagedSolver:
 *   Stage 1: Centers (DAVI 4x4 stage-1 net)
 *   Stage 2: Edge Pairing (GPU hand-coded EdgePairer)
 *   Stage 3: Parity Fix (deterministic OLL/PLL parity)
 *   Stage 4: 3x3 Finish (orient_3x3 + DAVI 3x3 net + beam search)
 *
 * Each entry includes a 40-move random 4x4 scramble and the verified
 * per-stage solution sequence that returns the cube to a solved state.
 */
export const STAGED_4X4_SOLVES = [
  {
    id: 'typical-81',
    title: 'Typical Solve (PLL Parity)',
    badge: '81 moves',
    summary: 'Matches the 81-move benchmark average · 14 ctr · 36 edg · 9 par · 22 fin',
    scramble: [
      'D', 'Rw', 'Dw2', 'B', 'Fw', 'D', "Lw'", "L'", 'D', 'Uw',
      'Bw2', 'Lw2', 'Rw', "Lw'", "Rw'", 'Uw', "D'", 'Fw', "B'", 'Uw',
      "F'", 'L', 'Bw', "Rw'", 'Dw2', 'F2', 'Rw2', "Uw'", 'B', 'L2',
      'D', "Uw'", "Fw'", 'U2', 'Fw', 'Rw2', 'R', "Dw'", 'D2', 'Rw'
    ],
    method_used: 'Staged 4x4 (Pairer + Beam)',
    expansions: 1734792,
    time_ms: 4800,
    stages: [
      {
        name: 'centers',
        moves: ["Bw'", "Uw'", 'R', 'D2', "F'", 'Rw2', 'Dw2', "F'", "Rw'", 'F2', 'B', 'Dw', 'Bw', "Lw'"]
      },
      {
        name: 'edges',
        moves: [
          'Bw', "L'", 'B', 'L', "Bw'", 'Dw', "B'", "D'", 'B', "Dw'",
          "U'", 'Bw', 'L', "B'", "L'", "Bw'", "U'", "Rw'", "U'", "L'",
          'U', 'Rw', 'Bw', "R'", 'B', 'R', "Bw'", "U'", "L'", 'Uw',
          'R', "B'", 'D', "R'", 'B', "Uw'"
        ]
      },
      {
        name: 'parity',
        moves: ['Rw2', 'R2', 'U2', 'Rw2', 'R2', 'Uw2', 'Rw2', 'R2', 'Uw2']
      },
      {
        name: 'finish',
        moves: [
          'B2', "L'", "R'", "B'", 'D', 'R', "B'", 'R2', 'U2', "B'",
          'D2', 'F2', 'D2', 'R2', 'F', 'D', 'B', "R'", "U'", "B'",
          'D', 'B2'
        ]
      }
    ]
  },
  {
    id: 'double-parity-96',
    title: 'Double Parity (OLL + PLL)',
    badge: '96 moves',
    summary: 'Full OLL + PLL parity resolution · 13 ctr · 32 edg · 31 par · 20 fin',
    scramble: [
      'U2', 'D', "B'", 'Fw2', "D'", "B'", "Lw'", "L'", "Lw'", 'R2',
      'Rw2', 'Uw2', 'L', "B'", 'Fw', 'U', 'Rw', 'B2', "Lw'", 'Dw2',
      'B', 'R2', "Dw'", 'D2', 'Dw', 'D', 'Dw2', 'D', 'Rw', 'F2',
      "Rw'", "U'", 'L', 'B2', 'L', 'R2', 'Dw2', 'D2', 'Lw', 'D'
    ],
    method_used: 'Staged 4x4 (Pairer + Beam)',
    expansions: 1407601,
    time_ms: 4600,
    stages: [
      {
        name: 'centers',
        moves: ['Dw', "F'", 'B2', 'R', "Bw'", "Uw'", "D'", 'Fw2', "Uw'", 'Rw2', 'U2', 'R2', "Fw'"]
      },
      {
        name: 'edges',
        moves: [
          'L', "Uw'", "L'", 'D', 'L', 'Uw', 'U', 'Rw', 'B', 'R',
          "B'", "Rw'", "Fw'", "D'", 'B', 'D', 'Fw', 'U2', "Fw'", "D'",
          'B', 'D', 'Fw', 'D', 'F', 'Dw', 'F', "L'", 'U', "F'",
          'L', "Dw'"
        ]
      },
      {
        name: 'parity',
        moves: [
          'Rw2', 'R2', 'B2', 'U2', 'Lw', "L'", 'U2', "Rw'", 'R', 'U2',
          'Rw', "R'", 'U2', 'F2', 'Rw', "R'", 'F2', "Lw'", 'L', 'B2',
          'Rw2', 'R2', 'Rw2', 'R2', 'U2', 'Rw2', 'R2', 'Uw2', 'Rw2', 'R2',
          'Uw2'
        ]
      },
      {
        name: 'finish',
        moves: [
          'B2', 'D', 'U', 'R2', 'F2', 'D2', "R'", 'D2', 'R', "U'",
          "R'", "L'", 'F2', 'L', 'F', 'L', 'F', 'L', "F'", "D'"
        ]
      }
    ]
  },
  {
    id: 'deep-edges-130',
    title: 'Tough Edge Pairing',
    badge: '130 moves',
    summary: 'Extended last-edges recovery · 15 ctr · 86 edg · 9 par · 20 fin',
    scramble: [
      "R'", "Uw'", 'R2', 'D', 'Dw2', 'Lw', "D'", "R'", 'L2', 'Dw2',
      'Lw2', 'Bw', 'Rw', 'R2', 'D', "Dw'", 'Fw2', 'Bw2', 'L2', "U'",
      'D2', "Uw'", "F'", 'R2', 'Rw2', "B'", 'Rw2', "Bw'", 'R2', "L'",
      "Bw'", "Dw'", "R'", "Dw'", 'Uw', 'Fw2', 'R', 'Bw2', 'L', 'D2'
    ],
    method_used: 'Staged 4x4 (Pairer + Beam)',
    expansions: 1786582,
    time_ms: 5100,
    stages: [
      {
        name: 'centers',
        moves: ['R2', "Dw'", 'L', 'Fw', 'D', "Bw'", "D'", 'F2', "Bw'", 'L2', 'Uw', "Bw'", 'Rw2', 'U', 'Lw']
      },
      {
        name: 'edges',
        moves: [
          'U', 'Fw', "D'", "F'", 'D', "Fw'", 'F', 'Rw', "F'", 'R',
          'F', "Rw'", 'Uw', "L'", 'U', 'L', "Uw'", "U'", 'Fw', 'L',
          'F', "L'", "Fw'", 'L', "Fw'", "L'", 'B', 'L', 'Fw', 'F2',
          'R2', 'Dw2', 'D2', 'B2', 'R2', 'Uw', "U'", 'R2', "Dw'", 'D',
          'R2', 'Dw', "D'", 'R2', 'F2', 'Dw', "D'", 'F2', "Uw'", 'U',
          'B2', 'Dw2', 'D2', 'R2', 'D', 'Dw2', 'D2', 'F2', 'L2', 'Uw',
          "U'", 'L2', "Dw'", 'D', 'L2', 'Dw', "D'", 'L2', 'B2', 'Dw',
          "D'", 'B2', "Uw'", 'U', 'F2', 'Dw2', 'D2', 'R', "F'", 'Uw',
          'F', "R'", 'D', "F'", 'R', "Uw'"
        ]
      },
      {
        name: 'parity',
        moves: ['Rw2', 'R2', 'U2', 'Rw2', 'R2', 'Uw2', 'Rw2', 'R2', 'Uw2']
      },
      {
        name: 'finish',
        moves: [
          'B2', 'L2', 'U2', "L'", 'D2', 'F', "D'", "F'", 'U', 'F2',
          'U', 'R', 'D2', 'B2', 'L2', 'B2', 'L2', 'U2', "B'", "F'"
        ]
      }
    ]
  }
];

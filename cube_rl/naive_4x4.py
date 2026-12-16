"""Naive beginner 4x4 Rubik's Cube solver (Reduction Method + Layer-by-Layer 3x3).

Implements the standard beginner's 4x4 reduction algorithm as described in:
https://www.speedcube.us/blogs/speedcubing-solutions/how-to-solve-a-4x4-rubiks-cube-complete-beginners-guide

Three stages, purely deterministic and hand-coded (no search, no ML):

  1. Centers   Solve the six 2x2 centers one by one in the guide's order
               (D/White, U/Yellow, F/Green, L/Orange, then R/Red & B/Blue
               together) using bar-building and center-preserving slice inserts.
  2. Edges     Pair the first 10 edges with outer-turn setups + slice, store
               into an unpaired U/D slot, and slice back; pair the last 2 edges
               with the slice-flip-slice algorithm (Uw' R U R' F R' F' R Uw).
  3. 3x3 LBL   Solve the reduced cube with the beginner Layer-by-Layer method
               (D cross -> D corners -> middle edges -> U cross -> align U
               cross -> position U corners -> orient U corners), applying the
               standard 4x4 OLL and PLL parity algorithms whenever encountered.

Usage:
    python -m cube_rl.naive_4x4 --test-set santa
    python -m cube_rl.naive_4x4 --test-set all
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import stages
from .coords import FACE_IDS, FACE_ORDER, cubie_centres, solved_state
from .edge_pairing import simplify
from .moves import apply_sequence, compose, move_permutation, move_table
from .notation import parse_sequence

N = 4

# Inner single-slice moves expanded into our 36-move outer+wide notation.
SLICE_TO_OUR: dict[str, tuple[str, ...]] = {
    "r": ("Rw", "R'"), "r'": ("Rw'", "R"), "r2": ("Rw2", "R2"),
    "l": ("Lw", "L'"), "l'": ("Lw'", "L"), "l2": ("Lw2", "L2"),
    "u": ("Uw", "U'"), "u'": ("Uw'", "U"), "u2": ("Uw2", "U2"),
    "d": ("Dw", "D'"), "d'": ("Dw'", "D"), "d2": ("Dw2", "D2"),
    "f": ("Fw", "F'"), "f'": ("Fw'", "F"), "f2": ("Fw2", "F2"),
    "b": ("Bw", "B'"), "b'": ("Bw'", "B"), "b2": ("Bw2", "B2"),
}

# Center sticker flat indices (r in {1, 2}, c in {1, 2}) per face.
FACE_CENTERS: dict[str, tuple[int, int, int, int]] = {
    face: (fid * 16 + 5, fid * 16 + 6, fid * 16 + 9, fid * 16 + 10)
    for fid, face in enumerate(FACE_ORDER)
}

# Whole-cube rotation specs: (axis, turns).
_ROT_SPECS: dict[str, tuple[str, int]] = {
    "x": ("x", 1), "x'": ("x", 3), "x2": ("x", 2),
    "y": ("y", 1), "y'": ("y", 3), "y2": ("y", 2),
    "z": ("z", 1), "z'": ("z", 3), "z2": ("z", 2),
}


def expand_moves(seq: str | list[str] | tuple[str, ...]) -> list[str]:
    """Expand a move sequence (which may contain inner slices r/l/u/d/f/b) into our tokens."""
    raw = seq.split() if isinstance(seq, str) else list(seq)
    out: list[str] = []
    for tok in raw:
        if not tok:
            continue
        if tok in SLICE_TO_OUR:
            out.extend(SLICE_TO_OUR[tok])
        else:
            out.append(tok)
    return out


@lru_cache(maxsize=None)
def _rot_tables() -> tuple[dict[str, np.ndarray], dict[str, dict[str, str]]]:
    """Permutations and move-translation maps for basic whole-cube rotations."""
    table = move_table(N)
    all_layers = (-3, -1, 1, 3)
    by_perm = {p.astype(np.int64).tobytes(): tok for tok, p in zip(table.tokens, table.perm)}
    perms: dict[str, np.ndarray] = {}
    maps: dict[str, dict[str, str]] = {}
    for name, (axis, turns) in _ROT_SPECS.items():
        rot = move_permutation(N, axis, all_layers, turns).astype(np.int64)
        rot_inv = np.argsort(rot)
        perms[name] = rot
        maps[name] = {
            tok: by_perm[compose(compose(rot, table[tok].astype(np.int64)), rot_inv).tobytes()]
            for tok in table.tokens
        }
    return perms, maps


@lru_cache(maxsize=None)
def _edge_geometry():
    """Precomputed 4x4 edge slots and wing sticker pairs.

    Each of the 12 edge slots has two wings; each wing is a pair of sticker indices
    ordered by face order (first face, second face) of the slot name.
    """
    centres = cubie_centres(N)
    slot_coords = {
        "UF": (0, 3, 3), "UR": (3, 3, 0), "UB": (0, 3, -3), "UL": (-3, 3, 0),
        "DF": (0, -3, 3), "DR": (3, -3, 0), "DB": (0, -3, -3), "DL": (-3, -3, 0),
        "FL": (-3, 0, 3), "FR": (3, 0, 3), "BL": (-3, 0, -3), "BR": (3, 0, -3),
    }
    # For each slot, group its 4 wing stickers into two cubies (each a 2-sticker wing).
    slot_wings: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}
    for name, coord in slot_coords.items():
        f0, f1 = FACE_IDS[name[0]], FACE_IDS[name[1]]
        by_cubie: dict[tuple[int, int, int], dict[int, int]] = {}
        for idx in range(96):
            c = tuple(int(v) for v in centres[idx])
            projected = tuple(0 if abs(v) == 1 else v for v in c)
            if projected == coord and sum(abs(v) == 3 for v in c) == 2:
                by_cubie.setdefault(c, {})[idx // 16] = idx
        # Order wings deterministically by cubie centre descending (so for E-layer
        # edges, y=+1 (top) is index 0 and y=-1 (bottom) is index 1).
        ordered = sorted(by_cubie.items(), key=lambda kv: kv[0], reverse=True)
        assert len(ordered) == 2, (name, ordered)
        slot_wings[name] = tuple((d[f0], d[f1]) for _, d in ordered)  # type: ignore[assignment]
    return slot_wings


@lru_cache(maxsize=None)
def _corner_geometry() -> dict[str, tuple[int, int, int]]:
    """For each of the 8 corners (named e.g. 'UFR'), its 3 sticker indices in name order."""
    centres = cubie_centres(N)
    corner_coords = {
        "UFR": (3, 3, 3), "UFL": (-3, 3, 3), "UBR": (3, 3, -3), "UBL": (-3, 3, -3),
        "DFR": (3, -3, 3), "DFL": (-3, -3, 3), "DBR": (3, -3, -3), "DBL": (-3, -3, -3),
    }
    out: dict[str, tuple[int, int, int]] = {}
    for name, coord in corner_coords.items():
        by_face: dict[int, int] = {}
        for idx in range(96):
            if tuple(int(v) for v in centres[idx]) == coord:
                by_face[idx // 16] = idx
        out[name] = (by_face[FACE_IDS[name[0]]], by_face[FACE_IDS[name[1]]], by_face[FACE_IDS[name[2]]])
    return out


class NaiveCube:
    """4x4 cube state with virtual whole-cube rotations (0 physical moves).

    All inspections and moves are expressed in the current virtual frame; physical
    moves in our 36-move notation are recorded in `self.moves`.
    """

    def __init__(self, state: np.ndarray):
        self.table = move_table(N)
        self.state = np.asarray(state, dtype=np.uint8).copy()
        self.move_map: dict[str, str] = {tok: tok for tok in self.table.tokens}
        self.moves: list[str] = []

    def rotate(self, seq: str) -> None:
        """Virtually rotate the cube (e.g. 'y', 'x2', 'y x') at zero move cost."""
        perms, maps = _rot_tables()
        for rot in seq.split():
            if not rot:
                continue
            self.state = self.state[perms[rot]]
            rmap = maps[rot]
            self.move_map = {tok: self.move_map[rmap[tok]] for tok in self.table.tokens}

    def do(self, seq: str | list[str] | tuple[str, ...]) -> None:
        """Apply a move sequence in the current frame and record physical moves."""
        for tok in expand_moves(seq):
            self.state = self.state[self.table[tok]]
            self.moves.append(self.move_map[tok])

    def face_centers(self, face: str) -> np.ndarray:
        return self.state[list(FACE_CENTERS[face])]

    def center_count(self, face: str, color: int) -> int:
        return int((self.face_centers(face) == color).sum())

    def edge_paired(self, slot: str) -> bool:
        (a0, a1), (b0, b1) = _edge_geometry()[slot]
        return bool(self.state[a0] == self.state[b0] and self.state[a1] == self.state[b1])

    def edge_colors(self, slot: str) -> tuple[int, int]:
        """Representative (face0, face1) colors of a paired edge."""
        (a0, a1), _ = _edge_geometry()[slot]
        return int(self.state[a0]), int(self.state[a1])

    def corner_colors(self, slot: str) -> tuple[int, int, int]:
        i0, i1, i2 = _corner_geometry()[slot]
        return int(self.state[i0]), int(self.state[i1]), int(self.state[i2])


# =============================================================================
# Part 1: Solve the Centers (D/White -> U/Yellow -> F/Green -> L/Orange -> R&B)
# =============================================================================

@lru_cache(maxsize=None)
def _center_templates() -> tuple[list[tuple[str, np.ndarray, int]], list[tuple[str, np.ndarray, int]]]:
    """Precomputed beginner center-insertion templates.

    `uf_templates` exchange center stickers between U and F while keeping D, L, R, B
    centers completely untouched.
    `ud_templates` exchange center stickers between U and D while keeping F, B, L, R
    centers completely untouched.
    """
    table = move_table(N)

    def seq_perm(seq: str) -> np.ndarray:
        perm = np.arange(96, dtype=np.int64)
        for tok in expand_moves(seq):
            perm = compose(perm, table[tok].astype(np.int64))
        return perm

    uf_algs = ("r U2 r'", "r U r'", "r U' r'", "r U' l' U r' U' l")
    uf: list[tuple[str, np.ndarray, int]] = []
    for f_set in ("", "F", "F'", "F2"):
        for u_set in ("", "U", "U'", "U2"):
            for alg in uf_algs:
                seq = " ".join(x for x in (f_set, u_set, alg) if x)
                uf.append((seq, seq_perm(seq), len(expand_moves(seq))))

    ud_algs = ("r2 U2 r2", "r2 U r2", "r2 U' r2")
    ud: list[tuple[str, np.ndarray, int]] = []
    for d_set in ("", "D", "D'", "D2"):
        for u_set in ("", "U", "U'", "U2"):
            for alg in ud_algs:
                seq = " ".join(x for x in (d_set, u_set, alg) if x)
                ud.append((seq, seq_perm(seq), len(expand_moves(seq))))

    return uf, ud


def _solve_top_center(cube: NaiveCube, color: int, fixed_faces: set[str]) -> None:
    """Solve the U center to `color` without disturbing any face in `fixed_faces`.

    Follows the beginner's guide: inserts a full 1x2 bar when available (r U2 r'
    or r2 U2 r2), otherwise inserts one piece at a time (r U r', r U' r', or
    the 3-piece/L2C commutator r U' l' U r' U' l).
    """
    uf_templates, ud_templates = _center_templates()
    u_idx = list(FACE_CENTERS["U"])
    side_rots = (("F", ""), ("R", "y"), ("B", "y2"), ("L", "y'"))

    for _ in range(16):
        cur = cube.center_count("U", color)
        if cur == 4:
            return

        # Pick the best beginner insertion from any non-fixed face containing `color`.
        best: tuple[int, int, str, str] | None = None  # (gain, -cost, pre_rot, seq)
        for face, rot in side_rots:
            if face in fixed_faces or cube.center_count(face, color) == 0:
                continue
            # Test in a rotated view with `face` on F.
            perms, _ = _rot_tables()
            view = cube.state[perms[rot]] if rot else cube.state
            for seq, perm, cost in uf_templates:
                gain = int((view[perm][u_idx] == color).sum()) - cur
                if gain > 0:
                    cand = (gain, -cost, rot, seq)
                    if best is None or cand > best:
                        best = cand

        if "D" not in fixed_faces and cube.center_count("D", color) > 0:
            for seq, perm, cost in ud_templates:
                gain = int((cube.state[perm][u_idx] == color).sum()) - cur
                if gain > 0:
                    cand = (gain, -cost, "", seq)
                    if best is None or cand > best:
                        best = cand

        if best is not None:
            _, _, rot, seq = best
            if rot:
                cube.rotate(rot)
            cube.do(seq)
            if rot:
                inv = {"y": "y'", "y'": "y", "y2": "y2"}[rot]
                cube.rotate(inv)
            continue

        # Rare case: remaining `color` piece is on D and U has 3 solved (so r2 U r2
        # wouldn't gain without moving a piece to F first). Since D is not fixed,
        # move a `color` piece from D onto an unfixed side face via a single r2/r.
        if "D" not in fixed_faces and cube.center_count("D", color) > 0:
            # Find an unfixed side face and rotate it to F, then bring D -> F with r'.
            for face, rot in side_rots:
                if face not in fixed_faces:
                    if rot:
                        cube.rotate(rot)
                    # Swap a piece between D and F while preserving other faces if needed.
                    # r2 U r2 changes U and D; if we instead do r U r' it moves F->U and D untouched.
                    # Actually, rotating D->F via `x` or using `r' F r` preserves B, L, R and moves D->F!
                    # Let's just find a 1-move or 3-move D->F transfer that preserves fixed_faces.
                    cube.do("r' F r")
                    if rot:
                        cube.rotate({"y": "y'", "y'": "y", "y2": "y2"}[rot])
                    break
        else:
            raise RuntimeError(f"Could not make progress solving center {color}")

    raise RuntimeError(f"Failed to solve center {color} within iteration limit")


def _solve_centers(cube: NaiveCube) -> None:
    """Part 1: Solve all 6 centers into the canonical layout (U=0, D=1, L=2, R=3, F=4, B=5).

    Guide order:
      1. D (1, White)
      2. U (0, Yellow, opposite D)
      3. F (4, Green, between D and U)
      4. L (2, Orange, adjacent to F)
      5. R (3, Red) & B (5, Blue) together (last two adjacent centers)
    """
    # 1. White center -> D (1). Hold D on U via x2.
    cube.rotate("x2")
    _solve_top_center(cube, FACE_IDS["D"], fixed_faces=set())
    cube.rotate("x2")  # D is back on D

    # 2. Yellow center -> U (0), opposite D. D is fixed.
    _solve_top_center(cube, FACE_IDS["U"], fixed_faces={"D"})

    # 3. Green center -> F (4). Put F on U (via x); now D_old is on F, U_old is on B.
    # Wait: x maps F->U, U->B, B->D, D->F. Let's check: fixed faces are {F, B}!
    cube.rotate("x")
    _solve_top_center(cube, FACE_IDS["F"], fixed_faces={"F", "B"})
    cube.rotate("x'")  # Back to canonical frame: D, U, F solved.

    # 4. Orange center -> L (2). Put L on U (via z); fixed faces D_old->L, U_old->R, F_old->F.
    # Check: z maps L->U, U->R, R->D, D->L, F->F, B->B. So fixed = {L, R, F}; unsolved = {U, D, B}.
    cube.rotate("z")
    _solve_top_center(cube, FACE_IDS["L"], fixed_faces={"L", "R", "F"})
    cube.rotate("z'")  # Back to canonical frame: D, U, F, L solved.

    # 5. Red (R=3) & Blue (B=5) together (last two adjacent centers).
    # Put R on U (via z'); fixed faces: D_old->R, U_old->L, F_old->F, L_old->D.
    # Only U (R_old) and B (B_old) are unsolved!
    cube.rotate("z'")
    _solve_top_center(cube, FACE_IDS["R"], fixed_faces={"D", "L", "R", "F"})
    cube.rotate("z")  # Back to canonical frame: all 6 centers solved!

    if not bool(stages.centers_solved(cube.state)):
        raise RuntimeError("Centers are not solved after Part 1")


# =============================================================================
# Part 2: Pair the Edges (Beginner Slice-Store-Restore + Last 2 Edges)
# =============================================================================

# Outer moves to bring any edge slot to FL (used for the first wing).
_TO_FL: dict[str, str] = {
    "FL": "",
    "UL": "L",
    "DL": "L'",
    "BL": "L2",
    "UF": "F'",
    "DF": "F",
    "FR": "F2",
    "UR": "U2 L",
    "UB": "U' L",
    "DR": "D2 L'",
    "DB": "D L'",
    "BR": "B2 L2",
}

# Outer moves from {U, D, R, B} ONLY to bring any non-FL edge slot to FR without touching FL.
_TO_FR_KEEP_FL: dict[str, str] = {
    "FR": "",
    "UR": "R'",
    "DR": "R",
    "BR": "R2",
    "UF": "U' R'",
    "UB": "U R'",
    "UL": "U2 R'",
    "DF": "D R",
    "DB": "D' R",
    "DL": "D2 R",
    "BL": "B2 R2",
}

# Flips FR in place without disturbing FL (uses only U, D, R, B).
_FLIP_FR_KEEP_FL = "R U' B' R2"

# Beginner Last-2-Edges flipping algorithm (from the guide).
_L2E_ALG = "Uw' R U R' F R' F' R Uw"


def _unpaired_slots(cube: NaiveCube) -> list[str]:
    return [slot for slot in _edge_geometry() if not cube.edge_paired(slot)]


def _wing_color_pair(cube: NaiveCube, slot: str, wing_idx: int) -> frozenset[int]:
    i0, i1 = _edge_geometry()[slot][wing_idx]
    return frozenset((int(cube.state[i0]), int(cube.state[i1])))


def _find_matching_wing(cube: NaiveCube, target_pair: frozenset[int], exclude_slot: str) -> str:
    for slot in _edge_geometry():
        if slot == exclude_slot:
            continue
        for w in (0, 1):
            if _wing_color_pair(cube, slot, w) == target_pair:
                return slot
    raise RuntimeError(f"Could not find matching wing for {target_pair}")


def _bring_unpaired_to_uf(cube: NaiveCube) -> bool:
    """Rotate U to put an unpaired edge at UF. Returns False if all U edges are paired."""
    for u_move in ("", "U", "U'", "U2"):
        if u_move:
            cube.do(u_move)
        if not cube.edge_paired("UF"):
            return True
        if u_move:
            inv = {"U": "U'", "U'": "U", "U2": "U2"}[u_move]
            cube.do(inv)
    return False


def _bring_unpaired_to_df(cube: NaiveCube) -> bool:
    """Rotate D to put an unpaired edge at DF. Returns False if all D edges are paired."""
    for d_move in ("", "D", "D'", "D2"):
        if d_move:
            cube.do(d_move)
        if not cube.edge_paired("DF"):
            return True
        if d_move:
            inv = {"D": "D'", "D'": "D", "D2": "D2"}[d_move]
            cube.do(inv)
    return False


def _pair_edges(cube: NaiveCube) -> None:
    """Part 2: Pair all 12 edges while preserving all 6 centers."""
    geom = _edge_geometry()

    for _ in range(30):
        unpaired = _unpaired_slots(cube)
        if not unpaired:
            return

        if len(unpaired) == 2:
            # --- Last 2 Edges (L2E) ---
            s1, s2 = unpaired[0], unpaired[1]
            if _TO_FL[s1]:
                cube.do(_TO_FL[s1])
            # Re-locate the other unpaired slot (it may have moved during _TO_FL).
            other = [s for s in _unpaired_slots(cube) if s != "FL"][0]
            if _TO_FR_KEEP_FL[other]:
                cube.do(_TO_FR_KEEP_FL[other])

            # L2E algorithm pairs FL_top with FR_top (and FL_bot with FR_bot) when
            # matching wings sit on the SAME horizontal layer. If diagonal, flip FR.
            if _wing_color_pair(cube, "FL", 0) != _wing_color_pair(cube, "FR", 0):
                cube.do(_FLIP_FR_KEEP_FL)
            cube.do(_L2E_ALG)
            return

        # --- Standard beginner edge pairing (unpaired >= 3) ---
        # 1. Pick an unpaired slot and move it to FL.
        first_slot = unpaired[0]
        if _TO_FL[first_slot]:
            cube.do(_TO_FL[first_slot])

        # 2. Pick FL's top wing and bring its matching wing to FR (without disturbing FL).
        target = _wing_color_pair(cube, "FL", 0)
        match_slot = _find_matching_wing(cube, target, exclude_slot="FL")
        if _TO_FR_KEEP_FL[match_slot]:
            cube.do(_TO_FR_KEEP_FL[match_slot])

        # 3. Put the matching wing in FR_bot (opposite horizontal slice from FL_top)
        #    so Uw' pairs FL_top with FR_bot into FR!
        if _wing_color_pair(cube, "FR", 1) != target:
            cube.do(_FLIP_FR_KEEP_FL)

        # 4. Ensure there is an unpaired edge in U or D (outside FL/FR) to swap in.
        #    If all 4 U-edges and all 4 D-edges are already paired, pull an unpaired
        #    edge from BL or BR up into U without touching FL or FR.
        u_has_unpaired = any(not cube.edge_paired(s) for s in ("UF", "UR", "UB", "UL"))
        d_has_unpaired = any(not cube.edge_paired(s) for s in ("DF", "DR", "DB", "DL"))
        if not u_has_unpaired and not d_has_unpaired:
            if not cube.edge_paired("BR"):
                cube.do("B U B'")
            else:
                cube.do("B' U' B")
            u_has_unpaired = True

        # 5. Slice Uw' to pair FL_top + FR_bot in FR, store FR into U (or D), slice back Uw.
        cube.do("Uw'")
        if u_has_unpaired:
            # Find an unpaired U-edge (note: Uw' rotated U-layer? Yes, Uw' moves U+u,
            # so U-layer edges are still the same 4 edges, just shifted by 90 deg).
            assert _bring_unpaired_to_uf(cube)
            cube.do("R U' R'")
        else:
            assert _bring_unpaired_to_df(cube)
            cube.do("R' D R")
        cube.do("Uw")

    raise RuntimeError("Edge pairing did not finish within iteration limit")


# =============================================================================
# Part 3: Solve Like a 3x3 (Beginner Layer-by-Layer) + OLL & PLL Parity
# =============================================================================

def _find_edge_3x3(cube: NaiveCube, c1: int, c2: int) -> tuple[str, tuple[int, int]]:
    """Find the slot and (face0, face1) colors of the paired edge with colors {c1, c2}."""
    target = {c1, c2}
    for slot in _edge_geometry():
        cols = cube.edge_colors(slot)
        if set(cols) == target:
            return slot, cols
    raise RuntimeError(f"Edge {target} not found")


def _find_corner_3x3(cube: NaiveCube, c1: int, c2: int, c3: int) -> tuple[str, tuple[int, int, int]]:
    """Find the slot and colors of the corner with colors {c1, c2, c3}."""
    target = {c1, c2, c3}
    for slot in _corner_geometry():
        cols = cube.corner_colors(slot)
        if set(cols) == target:
            return slot, cols
    raise RuntimeError(f"Corner {target} not found")


def _solve_d_cross(cube: NaiveCube) -> None:
    """Step 3.1: Solve the 4 bottom (D=1) cross edges."""
    d_col = FACE_IDS["D"]
    for _ in range(4):
        f_col = int(cube.face_centers("F")[0])
        slot, cols = _find_edge_3x3(cube, d_col, f_col)

        # If not already solved at DF, move it to U first (preserving already-solved D edges).
        if slot == "DF" and cols == (d_col, f_col):
            cube.rotate("y")
            continue

        if slot == "DF":
            cube.do("F2")
        elif slot == "DR":
            cube.do("R2")
        elif slot == "DB":
            cube.do("B2")
        elif slot == "DL":
            cube.do("L2")
        elif slot == "FR":
            cube.do("R U R'")
        elif slot == "FL":
            cube.do("L' U' L")
        elif slot == "BR":
            cube.do("R' U R")
        elif slot == "BL":
            cube.do("L U' L'")

        # Now the edge is in the U layer; rotate U to bring it to UF.
        slot, cols = _find_edge_3x3(cube, d_col, f_col)
        u_align = {"UF": "", "UR": "U", "UB": "U2", "UL": "U'"}[slot]
        if u_align:
            cube.do(u_align)

        # Insert from UF into DF.
        _, cols = _find_edge_3x3(cube, d_col, f_col)
        if cols[0] == d_col:
            cube.do("F2")
        else:
            cube.do("U' R' F R")

        cube.rotate("y")


def _solve_d_corners(cube: NaiveCube) -> None:
    """Step 3.2: Solve the 4 bottom (D=1) corners with the beginner R U R' U' method."""
    d_col = FACE_IDS["D"]
    for _ in range(4):
        f_col = int(cube.face_centers("F")[0])
        r_col = int(cube.face_centers("R")[0])
        slot, cols = _find_corner_3x3(cube, d_col, f_col, r_col)

        if slot == "DFR" and cols == (d_col, f_col, r_col):
            cube.rotate("y")
            continue

        # If in the D layer (wrong spot or twisted), pop it up to U.
        if slot == "DFR":
            cube.do("R U R' U'")
        elif slot == "DFL":
            cube.do("L' U' L")
        elif slot == "DBR":
            cube.do("R' U R")
        elif slot == "DBL":
            cube.do("L U' L'")

        # Rotate U to place the corner at UFR (directly above DFR).
        slot, _ = _find_corner_3x3(cube, d_col, f_col, r_col)
        u_align = {"UFR": "", "UBR": "U", "UBL": "U2", "UFL": "U'"}[slot]
        if u_align:
            cube.do(u_align)

        # Repeat R U R' U' until solved in DFR (at most 5 times).
        for _ in range(6):
            if cube.corner_colors("DFR") == (d_col, f_col, r_col):
                break
            cube.do("R U R' U'")

        cube.rotate("y")


def _solve_middle_edges(cube: NaiveCube) -> None:
    """Step 3.3: Solve the 4 middle-layer edges with beginner right/left insertion."""
    for _ in range(4):
        f_col = int(cube.face_centers("F")[0])
        r_col = int(cube.face_centers("R")[0])
        slot, cols = _find_edge_3x3(cube, f_col, r_col)

        if slot == "FR" and cols == (f_col, r_col):
            cube.rotate("y")
            continue

        # If stuck in an E-layer slot, pop it out to U using the right-insert algorithm.
        if slot in ("FR", "BR", "BL", "FL"):
            pop_rot = {"FR": "", "BR": "y", "BL": "y2", "FL": "y'"}[slot]
            inv_rot = {"": "", "y": "y'", "y2": "y2", "y'": "y"}[pop_rot]
            if pop_rot:
                cube.rotate(pop_rot)
            cube.do("U R U' R' U' F' U F")
            if inv_rot:
                cube.rotate(inv_rot)

        # Now the edge is in the U layer.
        slot, cols = _find_edge_3x3(cube, f_col, r_col)
        if cols[1] == f_col:
            # Side sticker matches F -> align to UF and insert to the right (FR).
            u_align = {"UF": "", "UR": "U", "UB": "U2", "UL": "U'"}[slot]
            if u_align:
                cube.do(u_align)
            cube.do("U R U' R' U' F' U F")
        else:
            # Side sticker matches R -> align to UR and insert to the left (from R's view, into FR).
            u_align = {"UR": "", "UB": "U", "UL": "U2", "UF": "U'"}[slot]
            if u_align:
                cube.do(u_align)
            cube.rotate("y")
            cube.do("U' L' U L U F U' F'")
            cube.rotate("y'")

        cube.rotate("y")


def _solve_u_cross_and_oll_parity(cube: NaiveCube) -> bool:
    """Step 3.4: Orient U-layer edges into the U cross; fix 4x4 OLL parity if present."""
    u_col = FACE_IDS["U"]
    oll_parity = False

    def oriented_u_edges() -> list[str]:
        return [s for s in ("UF", "UR", "UB", "UL") if cube.edge_colors(s)[0] == u_col]

    ori = oriented_u_edges()
    if len(ori) % 2 == 1:
        # 4x4 OLL Parity: odd number of oriented U edges (impossible on a 3x3).
        oll_parity = True
        cube.do(stages.OLL_PARITY_ALG)
        ori = oriented_u_edges()

    for _ in range(4):
        if len(ori) == 4:
            return oll_parity
        if len(ori) == 0:
            cube.do("F R U R' U' F'")
        elif set(ori) in ({"UL", "UR"}, {"UF", "UB"}):
            # Line: hold horizontal (UL, UR).
            if set(ori) == {"UF", "UB"}:
                cube.do("U")
            cube.do("F R U R' U' F'")
        else:
            # L-shape: hold at UL and UB.
            while set(oriented_u_edges()) != {"UL", "UB"}:
                cube.do("U")
            cube.do("F R U R' U' F'")
        ori = oriented_u_edges()

    raise RuntimeError("Failed to form U cross")


def _align_u_cross(cube: NaiveCube) -> None:
    """Step 3.5: Permute U-layer edges to match their side centers (R U R' U R U2 R')."""
    def matching() -> list[str]:
        return [
            s for s in ("UF", "UR", "UB", "UL")
            if cube.edge_colors(s)[1] == int(cube.face_centers(s[1])[0])
        ]

    for _ in range(4):
        # Rotate U to maximize matching edges.
        best_u, best_m = "", matching()
        for u_try in ("U", "U2", "U'"):
            cube.do(u_try)
            m = matching()
            if len(m) > len(best_m):
                best_u, best_m = u_try, m
            cube.do({"U": "U'", "U2": "U2", "U'": "U"}[u_try])
        if best_u:
            cube.do(best_u)

        m = matching()
        if len(m) == 4:
            return
        if len(m) == 2 and set(m) in ({"UF", "UB"}, {"UL", "UR"}):
            # Opposite edges match -> apply Sune once to get 2 adjacent.
            cube.do("R U R' U R U2 R'")
            continue
        # Two adjacent edges match -> hold them at UB and UR, then Sune + U.
        while set(matching()) != {"UB", "UR"}:
            cube.rotate("y")
        cube.do("R U R' U R U2 R' U")

    raise RuntimeError("Failed to align U cross edges")


def _position_u_corners_and_pll_parity(cube: NaiveCube) -> bool:
    """Step 3.6: Position U-layer corners (U R U' L' U R' U' L); fix PLL parity if needed."""
    slots = ("UFR", "UBR", "UBL", "UFL")
    pll_parity = False

    def corner_perm() -> list[int]:
        expected = [{int(cube.face_centers(f)[0]) for f in s} for s in slots]
        return [expected.index(set(cube.corner_colors(s))) for s in slots]

    def perm_is_odd(p: list[int]) -> bool:
        inversions = sum(p[i] > p[j] for i in range(4) for j in range(i + 1, 4))
        return inversions % 2 == 1

    if perm_is_odd(corner_perm()):
        # 4x4 PLL Parity: odd permutation of U corners relative to aligned U edges
        # (either 2 swapped corners or a 4-cycle of corners).
        pll_parity = True
        cube.do(stages.PLL_PARITY_ALG)
        _align_u_cross(cube)

    def correct_corners() -> list[str]:
        p = corner_perm()
        return [slots[i] for i in range(4) if p[i] == i]

    corr = correct_corners()
    for _ in range(4):
        if len(corr) == 4:
            return pll_parity
        if len(corr) == 1:
            while "UFR" not in correct_corners():
                cube.rotate("y")
        cube.do("U R U' L' U R' U' L")
        corr = correct_corners()

    raise RuntimeError("Failed to position U corners")


def _orient_u_corners(cube: NaiveCube) -> None:
    """Step 3.7: Orient U-layer corners with R' D' R D (turning only U between corners)."""
    u_col = FACE_IDS["U"]
    for _ in range(4):
        for _ in range(6):
            if cube.corner_colors("UFR")[0] == u_col:
                break
            cube.do("R' D' R D")
        cube.do("U")

    # Align U layer so all side colors match.
    for _ in range(4):
        if cube.edge_colors("UF")[1] == int(cube.face_centers("F")[0]):
            return
        cube.do("U")

    raise RuntimeError("Failed to finish U layer")


# =============================================================================
# Top-level solver & evaluation CLI
# =============================================================================

@dataclass
class NaiveResult:
    solved: bool
    path: list[str] = field(default_factory=list)
    stage_moves: dict[str, int] = field(default_factory=dict)
    oll_parity: bool = False
    pll_parity: bool = False
    seconds: float = 0.0


def _orient_to_canonical_centers(cube: NaiveCube) -> None:
    """Virtually rotate a cube with solved centers so U=0, D=1, L=2, R=3, F=4, B=5."""
    # Put color 0 on U.
    for face, rot in (("U", ""), ("D", "x2"), ("F", "x"), ("B", "x'"), ("L", "z"), ("R", "z'")):
        if int(cube.face_centers(face)[0]) == FACE_IDS["U"]:
            if rot:
                cube.rotate(rot)
            break
    # Put color 4 on F.
    for _ in range(4):
        if int(cube.face_centers("F")[0]) == FACE_IDS["F"]:
            return
        cube.rotate("y")


def solve(state: np.ndarray) -> NaiveResult:
    """Solve any legal 4x4 state using the beginner's reduction method."""
    began = time.perf_counter()
    cube = NaiveCube(state)
    stage_moves: dict[str, int] = {}

    def checkpoint(name: str, start_len: int) -> int:
        cur = len(cube.moves)
        stage_moves[name] = cur - start_len
        return cur

    pos = 0
    if not bool(stages.centers_solved(cube.state)):
        _solve_centers(cube)
    else:
        _orient_to_canonical_centers(cube)
    pos = checkpoint("centers", pos)

    if not bool(stages.edges_paired(cube.state)):
        _pair_edges(cube)
    pos = checkpoint("edges", pos)

    _orient_to_canonical_centers(cube)
    _solve_d_cross(cube)
    _solve_d_corners(cube)
    _solve_middle_edges(cube)
    oll_parity = _solve_u_cross_and_oll_parity(cube)
    _align_u_cross(cube)
    pll_parity = _position_u_corners_and_pll_parity(cube)
    _orient_u_corners(cube)
    checkpoint("finish_3x3", pos)

    path = simplify(cube.moves)
    final = apply_sequence(np.asarray(state, dtype=np.uint8), path, move_table(N))
    faces = final.reshape(6, N * N)
    is_solved = bool((faces == faces[:, :1]).all())

    return NaiveResult(
        solved=is_solved,
        path=path,
        stage_moves=stage_moves,
        oll_parity=oll_parity,
        pll_parity=pll_parity,
        seconds=time.perf_counter() - began,
    )


def run_on_test_set(test_set: str, limit: int | None = None) -> dict:
    """Run the naive solver on an eval_4x4 test set and return an eval_4x4 report."""
    from . import eval_4x4

    states = eval_4x4.load_test_set(test_set)[:limit]
    solutions: list[str | None] = []
    seconds: list[float] = []
    for state in states:
        res = solve(state)
        solutions.append(" ".join(res.path) if res.solved else None)
        seconds.append(round(res.seconds, 4))
    return eval_4x4.score(
        test_set,
        solutions,
        seconds,
        solver="naive",
        limit=limit,
        config={
            "model": "beginner-reduction",
            "guide": "https://www.speedcube.us/blogs/speedcubing-solutions/how-to-solve-a-4x4-rubiks-cube-complete-beginners-guide",
        },
    )


def main(argv=None):
    from . import eval_4x4

    parser = argparse.ArgumentParser(description="Evaluate the naive beginner 4x4 solver on shared test sets.")
    parser.add_argument("--test-set", choices=(*eval_4x4.TEST_SETS, "all"), default="all")
    parser.add_argument("--limit", type=int, help="only the first LIMIT cubes per test set")
    parser.add_argument("--out", type=Path, help="report path (only valid for a single test set)")
    args = parser.parse_args(argv)

    sets = eval_4x4.TEST_SETS if args.test_set == "all" else (args.test_set,)
    exit_code = 0
    for name in sets:
        report = run_on_test_set(name, args.limit)
        out = eval_4x4.write_report(report, "beginner", args.out if len(sets) == 1 else None)
        exit_code |= eval_4x4.print_summary(report, out)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()

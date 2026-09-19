"""Token parsing and named move subsets.

The move set is 18 outer turns plus, from N=4, 18 wide turns. Inner slices are
excluded as redundant (`2U == Uw U'`) and whole-cube rotations are excluded as
non-moves; together the 36 tokens generate the full group and match WCA notation.
Lowercase `u` is accepted as input and always normalised to `Uw`.
"""

from __future__ import annotations

import re

from .moves import SUFFIX_QUARTERS, FACE_SPECS, MoveTable, move_table, standard_tokens

_TOKEN = re.compile(r"^([UDLRFBudlrfb])(w?)('|2)?$")

_EXCLUDED = {
    **{t: "inner slices are redundant (2U == Uw U')" for t in ("M", "E", "S")},
    **{t: "whole-cube rotations do not change the solved set" for t in ("x", "y", "z")},
}


def parse_token(token: str) -> str:
    """Normalise one token, e.g. 'u2' -> 'Uw2'. Raises ValueError on anything else."""
    base = token.rstrip("'2")
    if base in _EXCLUDED:
        raise ValueError(f"move {token!r} is not in the move set: {_EXCLUDED[base]}")

    match = _TOKEN.match(token)
    if match is None:
        raise ValueError(f"unparseable move token: {token!r}")

    face, wide, suffix = match.groups()
    wide = "w" if (wide == "w" or face.islower()) else ""
    return f"{face.upper()}{wide}{suffix or ''}"


def parse_sequence(sequence: str) -> list[str]:
    return [parse_token(t) for t in sequence.split()]


def inverse_token(token: str) -> str:
    token = parse_token(token)
    if token.endswith("2"):
        return token
    return token[:-1] if token.endswith("'") else token + "'"


def inverse_sequence(tokens) -> list[str]:
    return [inverse_token(t) for t in reversed(list(tokens))]


def outer_tokens(n: int) -> list[str]:
    return [t for t in standard_tokens(n) if "w" not in t]


def wide_tokens(n: int) -> list[str]:
    return [t for t in standard_tokens(n) if "w" in t]


# Stage 3 finishes an already-reduced 4x4 as a 3x3, so it must not use wide turns:
# they would break the reduction that stages 1 and 2 established.
STAGE_MOVE_SETS = {
    "centers": standard_tokens,
    "edges": standard_tokens,
    "finish": outer_tokens,
    "unstaged": standard_tokens,
}


def stage_tokens(n: int, stage: str) -> list[str]:
    if stage not in STAGE_MOVE_SETS:
        raise ValueError(f"unknown stage {stage!r}; expected one of {sorted(STAGE_MOVE_SETS)}")
    return STAGE_MOVE_SETS[stage](n)


def stage_move_ids(n: int, stage: str, table: MoveTable | None = None):
    table = table or move_table(n)
    return table.subset(stage_tokens(n, stage))

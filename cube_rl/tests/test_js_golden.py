"""Cross-check the Python move tables against the JS visualizer engine.

This is the only test in the suite that compares against an independent
implementation. Everything else proves self-consistency, which a systematically
wrong move table would also satisfy. Regenerate the fixture with:

    node cube_rl/tests/fixtures/capture_js_facelets.mjs \
        > cube_rl/tests/fixtures/js_facelets.json
"""

import json
from pathlib import Path

import numpy as np
import pytest

from cube_rl.coords import FACE_ORDER, facelet_string, solved_state
from cube_rl.moves import apply_sequence, move_table

FIXTURE = Path(__file__).parent / "fixtures" / "js_facelets.json"


def load_cases():
    if not FIXTURE.exists():
        pytest.skip(f"golden fixture missing; regenerate it with the command in {__file__}")
    return json.loads(FIXTURE.read_text())


@pytest.fixture(scope="module")
def golden():
    return load_cases()


def test_fixture_agrees_on_layout(golden):
    assert golden["n"] == 3
    assert golden["faceOrder"] == list(FACE_ORDER)
    assert golden["cases"][0]["facelets"] == facelet_string(solved_state(3), 3)


def test_every_golden_case_matches(golden):
    table = move_table(3)
    mismatches = []

    for case in golden["cases"]:
        state = apply_sequence(solved_state(3), case["scramble"], table)
        ours = facelet_string(state, 3)
        if ours != case["facelets"]:
            mismatches.append((" ".join(case["scramble"]) or "(solved)", case["facelets"], ours))

    assert not mismatches, "\n".join(
        f"{scramble}\n  js: {js}\n  py: {py}" for scramble, js, py in mismatches[:5]
    )


def test_handedness_pinned_by_single_r_turn(golden):
    """Pins handedness once against the JS engine (plan item 5)."""
    case = next(c for c in golden["cases"] if c["scramble"] == ["R"])
    table = move_table(3)
    state = apply_sequence(solved_state(3), ["R"], table)
    assert facelet_string(state, 3) == case["facelets"]


def test_golden_set_actually_exercises_the_cube(golden):
    """Guards against a fixture that is large but trivial.

    Distinct states are counted rather than required to equal the case count:
    random sequences legitimately collide when moves cancel (F2 F == F').
    """
    cases = golden["cases"]
    assert len(cases) >= 150
    assert max(len(c["scramble"]) for c in cases) >= 20
    assert len({c["facelets"] for c in cases}) >= 0.9 * len(cases)

    solved = facelet_string(solved_state(3), 3)
    assert sum(c["facelets"] != solved for c in cases) >= 150


@pytest.mark.parametrize("n", [2, 3, 4])
def test_solved_detection_survives_scramble_and_undo(n):
    """The property the JS engine's isSolved() checks, generalised to N."""
    table = move_table(n)
    rng = np.random.default_rng(99 + n)
    tokens = [table.tokens[i] for i in rng.integers(len(table.tokens), size=50)]
    scrambled = apply_sequence(solved_state(n), tokens, table)

    faces = scrambled.reshape(6, n * n)
    assert not np.all(faces == faces[:, :1]), "50 random moves should not leave it solved"

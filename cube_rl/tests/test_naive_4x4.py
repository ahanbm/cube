import json

import numpy as np
import pytest

from cube_rl import eval_4x4, naive_4x4, stages
from cube_rl.coords import solved_state
from cube_rl.moves import apply_sequence, move_table, standard_tokens
from cube_rl.notation import parse_sequence

SOLVED = solved_state(4)
TABLE = move_table(4)
TOKENS = standard_tokens(4)


def _scramble(seed: int, depth: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return apply_sequence(SOLVED, rng.choice(TOKENS, depth), TABLE)


def test_solved_and_rotated_cubes_take_zero_moves():
    res = naive_4x4.solve(SOLVED)
    assert res.solved and res.path == []

    # Whole-cube rotation Rw Lw' is still solved in another orientation.
    rotated = apply_sequence(SOLVED, ["Rw", "Lw'"], TABLE)
    res_rot = naive_4x4.solve(rotated)
    assert res_rot.solved and res_rot.path == []


def test_naive_cube_virtual_rotations_match_physical_moves():
    s = _scramble(7, depth=15)
    cube = naive_4x4.NaiveCube(s)
    cube.do("R U' Fw2")
    cube.rotate("y")
    cube.do("r U r'")
    cube.rotate("x2")
    cube.do("Uw' R U R' F R' F' R Uw")
    cube.rotate("z'")
    cube.do("L' D2 B")

    replayed = apply_sequence(s, cube.moves, TABLE)
    # cube.state must equal replayed under one of the 24 whole-cube rotations.
    rotations = stages.whole_cube_rotations(4)
    assert any(np.array_equal(replayed[rot], cube.state) for rot in rotations)


def test_centers_and_edges_stages_preserve_invariants():
    for seed in range(10):
        cube = naive_4x4.NaiveCube(_scramble(seed, depth=50))
        naive_4x4._solve_centers(cube)
        assert bool(stages.centers_solved(cube.state))
        naive_4x4._pair_edges(cube)
        assert bool(stages.is_reduced(cube.state))


@pytest.mark.parametrize(
    "algs, expect_oll, expect_pll",
    [
        ([], False, False),
        ([stages.OLL_PARITY_ALG], True, False),
        ([stages.PLL_PARITY_ALG], False, True),
        ([stages.OLL_PARITY_ALG, stages.PLL_PARITY_ALG], True, True),
    ],
)
def test_parity_cases_are_detected_and_solved(algs, expect_oll, expect_pll):
    state = SOLVED.copy()
    for alg in algs:
        state = apply_sequence(state, parse_sequence(alg), TABLE)
    # Add some outer-turn scrambling so the 3x3 stage does real work too.
    state = apply_sequence(state, ["R", "U", "F'", "D2", "L", "B'"], TABLE)

    res = naive_4x4.solve(state)
    assert res.solved
    assert res.oll_parity is expect_oll
    assert res.pll_parity is expect_pll
    replayed = apply_sequence(state, res.path, TABLE)
    assert eval_4x4.solved_any_orientation(replayed)


def test_solves_random_scrambles_across_depths():
    rng = np.random.default_rng(123)
    for depth in (1, 5, 25, 100):
        for _ in range(5):
            state = apply_sequence(SOLVED, rng.choice(TOKENS, depth), TABLE)
            res = naive_4x4.solve(state)
            assert res.solved
            assert eval_4x4.solved_any_orientation(apply_sequence(state, res.path, TABLE))


def test_eval_4x4_run_naive_command_and_summary(tmp_path):
    pytest.importorskip("torch")
    out = tmp_path / "naive-santa.json"
    with pytest.raises(SystemExit) as exit_:
        eval_4x4.main(["run-naive", "--test-set", "santa", "--limit", "3", "--out", str(out)])
    assert exit_.value.code == 0

    report = json.loads(out.read_text())
    assert report["solver"] == "naive"
    assert report["test_set"] == "santa"
    assert report["summary"]["cubes"] == 3
    assert report["summary"]["solved"] == 3
    assert report["summary"]["found_but_not_solved"] == 0
    assert report["summary"]["mean_uqtm"] > 0
    assert report["summary"]["mean_our_moves"] > 0
    assert report["summary"]["mean_seconds"] > 0

    rows = eval_4x4.collect([out])
    assert len(rows) == 1
    assert rows[0]["solver"] == "naive"
    assert rows[0]["model"] == "beginner-reduction"
    written = eval_4x4.write_summary(rows, tmp_path / "summary")
    assert "| naive | beginner-reduction | santa | 3 |" in written[1].read_text()

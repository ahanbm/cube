import pytest

torch = pytest.importorskip("torch")

from cube_rl.coords import FACE_ORDER  # noqa: E402
from cube_rl.engine import CubeEngine  # noqa: E402
from cube_rl.search import verify_path, zero_heuristic  # noqa: E402
from cube_rl.serve import parse_facelets, solve  # noqa: E402


@pytest.fixture(scope="module")
def engine():
    return CubeEngine(2, device="cpu")


def letters(state):
    return "".join(FACE_ORDER[c] for c in state.tolist())


def test_parse_facelets_round_trips(engine):
    state = engine.apply_sequence(engine.solved(1), "R U F' D2".split())[0]
    assert torch.equal(parse_facelets(letters(state), engine), state)


@pytest.mark.parametrize("bad", ["", "U" * 24, "X" * 24, "UUUU" * 6 + "U"])
def test_parse_facelets_rejects_malformed(engine, bad):
    with pytest.raises(ValueError):
        parse_facelets(bad, engine)


def test_solve_returns_a_working_solution(engine):
    state = engine.apply_sequence(engine.solved(1), "R U F' R2".split())[0]
    reply = solve(engine, zero_heuristic, letters(state))
    assert verify_path(engine, state, reply["moves"])
    assert reply["seconds"] >= 0 and reply["nodes"] > 0

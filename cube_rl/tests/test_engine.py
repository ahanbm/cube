import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cube_rl.coords import solved_state  # noqa: E402
from cube_rl.engine import CubeEngine, select_device  # noqa: E402
from cube_rl.moves import apply_sequence, move_table  # noqa: E402
from cube_rl.notation import stage_tokens  # noqa: E402

SIZES = [2, 3, 4]
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def numpy_scrambles(n, batch, seed, depth=30):
    """Reference states built with the NumPy engine from moves.py."""
    table = move_table(n)
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(batch):
        ids = rng.integers(len(table.tokens), size=rng.integers(0, depth + 1))
        states.append(apply_sequence(solved_state(n), [table.tokens[i] for i in ids], table))
    return np.stack(states)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", SIZES)
def test_apply_move_matches_numpy_reference(n, device):
    engine = CubeEngine(n, device=device)
    table = move_table(n)
    states = numpy_scrambles(n, 64, seed=n)
    move_ids = np.random.default_rng(7).integers(engine.num_moves, size=64)

    ours = engine.apply_move(
        torch.as_tensor(states, device=device), torch.as_tensor(move_ids, device=device)
    ).cpu().numpy()
    expected = np.stack([s[table.perm[m]] for s, m in zip(states, move_ids)])
    assert np.array_equal(ours, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", SIZES)
def test_expand_matches_each_move_applied_separately(n, device):
    engine = CubeEngine(n, device=device)
    table = move_table(n)
    states = numpy_scrambles(n, 16, seed=10 + n)

    successors = engine.expand(torch.as_tensor(states, device=device)).cpu().numpy()
    assert successors.shape == (16, engine.num_moves, engine.num_stickers)
    for b in range(16):
        for m in range(engine.num_moves):
            assert np.array_equal(successors[b, m], states[b][table.perm[m]])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", SIZES)
def test_apply_sequence_matches_numpy_reference(n, device):
    engine = CubeEngine(n, device=device)
    sequence = ["R", "U", "R'", "U'", "F2", "B'"]
    ours = engine.apply_sequence(engine.solved(1), sequence).cpu().numpy()[0]
    assert np.array_equal(ours, apply_sequence(solved_state(n), sequence, move_table(n)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", SIZES)
def test_scrambles_replay_exactly_through_the_numpy_engine(n, device):
    """Redraw the same random numbers and rebuild every state with the reference engine."""
    engine = CubeEngine(n, device=device)
    table = move_table(n)
    batch, max_depth = 32, 12

    states, depths = engine.random_scrambles(
        batch, max_depth, generator=torch.Generator().manual_seed(5)
    )

    g = torch.Generator().manual_seed(5)
    ref_depths = torch.randint(0, max_depth + 1, (batch,), generator=g)
    ref_moves = torch.randint(0, engine.num_moves, (max_depth, batch), generator=g)

    assert torch.equal(depths.cpu(), ref_depths)
    for b in range(batch):
        tokens = [engine.tokens[ref_moves[t, b]] for t in range(int(ref_depths[b]))]
        expected = apply_sequence(solved_state(n), tokens, table)
        assert np.array_equal(states[b].cpu().numpy(), expected)


@pytest.mark.parametrize("n", SIZES)
def test_scrambles_are_identical_across_devices(n):
    if len(DEVICES) < 2:
        pytest.skip("only one device available")
    results = [
        CubeEngine(n, device=d).random_scrambles(
            256, 20, generator=torch.Generator().manual_seed(42)
        )
        for d in DEVICES
    ]
    (s0, d0), (s1, d1) = [(s.cpu(), d.cpu()) for s, d in results]
    assert torch.equal(s0, s1) and torch.equal(d0, d1)


@pytest.mark.parametrize("device", DEVICES)
def test_depth_bounds_are_respected(device):
    engine = CubeEngine(3, device=device)
    _, depths = engine.random_scrambles(1000, 9, min_depth=4)
    assert int(depths.min()) >= 4 and int(depths.max()) <= 9

    states, _ = engine.random_scrambles(8, 0)
    assert bool(engine.is_goal(states).all())

    with pytest.raises(ValueError):
        engine.random_scrambles(8, 3, min_depth=5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "n,sequence,goal",
    [
        (2, [], True),
        (2, ["U", "D'"], True),        # whole-cube rotation of a 2x2
        (2, ["R"], False),
        (3, ["U", "D'"], False),       # 3x3 centres never move
        (4, ["Uw", "Dw'"], True),      # whole-cube rotation of a 4x4
        (4, ["Uw"], False),
        (4, ["U", "D'"], False),
    ],
)
def test_goal_is_solved_up_to_rotation(n, sequence, goal, device):
    engine = CubeEngine(n, device=device)
    state = engine.apply_sequence(engine.solved(1), sequence)
    assert bool(engine.is_goal(state)[0]) is goal


@pytest.mark.parametrize("device", DEVICES)
def test_goal_check_works_on_expanded_batches(device):
    engine = CubeEngine(2, device=device)
    successors = engine.expand(engine.solved(3))
    assert engine.is_goal(successors).shape == (3, engine.num_moves)


def test_restricted_move_set():
    engine = CubeEngine(4, tokens=stage_tokens(4, "finish"), device="cpu")
    assert engine.num_moves == 18
    assert all("w" not in t for t in engine.tokens)


def test_lowercase_tokens_are_normalised():
    engine = CubeEngine(4, tokens=["u", "R"], device="cpu")
    assert engine.tokens == ("Uw", "R")


def test_device_selection_respects_explicit_choice():
    assert select_device("cpu").type == "cpu"
    assert select_device().type in {"cuda", "mps", "cpu"}

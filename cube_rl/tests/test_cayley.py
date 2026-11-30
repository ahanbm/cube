import numpy as np
import pytest

pytest.importorskip("torch")  # the CayleyPy data files are torch tensors

from cube_rl.cayley import (  # noqa: E402
    LAYERS,
    _shortest_on_axis,
    cayley_moves,
    cayley_turn,
    layer_permutation,
    load_states,
    mapping,
    our_length,
    our_turns,
    to_cayley_names,
    to_our_tokens,
    to_ours,
    to_theirs,
    uqtm_length,
)
from cube_rl.coords import solved_state  # noqa: E402
from cube_rl.moves import apply_sequence, move_table, standard_tokens  # noqa: E402

TARGET = load_states("p002-t000").reshape(-1)
SOLVED = solved_state(4)
TABLE = move_table(4)


def apply_cayley(state, names):
    _, perms = cayley_moves()
    index = {name: i for i, name in enumerate(cayley_moves()[0])}
    for name in names:
        state = state[..., perms[index[name]]]
    return state


def random_cayley_names(rng, length):
    names = cayley_moves()[0]
    return [names[i] for i in rng.integers(len(names), size=length)]


# --- the mapping ------------------------------------------------------------------


def test_mapping_is_a_permutation_and_faces_line_up():
    sigma, colours = mapping()
    assert sorted(sigma.tolist()) == list(range(96))
    # CayleyPy faces U, F, R, B, L, D -> our colour ids (U, D, L, R, F, B order)
    assert colours.tolist() == [0, 4, 3, 5, 2, 1]


def test_solved_states_correspond():
    assert np.array_equal(to_ours(TARGET), SOLVED)
    assert np.array_equal(to_theirs(SOLVED), TARGET)


def test_every_move_acts_as_its_layer_turn():
    states = load_states("p002-t000-santa")
    names, perms = cayley_moves()
    for name, perm in zip(names, perms):
        expected = to_ours(states)[:, layer_permutation(cayley_turn(name))]
        assert np.array_equal(to_ours(states[:, perm]), expected), name


def test_f0_r0_d0_are_our_f_r_d():
    # checked against our engine's move table, not the layer turns the mapping used
    for name, token in [("f0", "F"), ("r0", "R"), ("d0", "D"), ("f3'", "B"), ("r3'", "L"), ("d3'", "U")]:
        assert np.array_equal(to_ours(apply_cayley(TARGET, [name])), SOLVED[TABLE[token]]), name


def test_round_trips():
    for name in ("p002-t000-santa", "p002-t000-rnd"):
        states = load_states(name)
        assert np.array_equal(to_theirs(to_ours(states)), states)
    rng = np.random.default_rng(0)
    ours = np.stack([apply_sequence(SOLVED, rng.choice(standard_tokens(4), 40), TABLE) for _ in range(20)])
    assert np.array_equal(to_ours(to_theirs(ours)), ours)


def test_test_sets_convert_to_full_colourings():
    santa, rnd = load_states("p002-t000-santa"), load_states("p002-t000-rnd")
    assert santa.shape == (43, 96) and rnd.shape == (100, 96)
    for states in (santa, rnd):
        counts = np.apply_along_axis(np.bincount, 1, to_ours(states), minlength=6)
        assert (counts == 16).all()


# --- moves and lengths ------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_cayley_solutions_translate_to_our_tokens(seed):
    names = random_cayley_names(np.random.default_rng(seed), 40)
    tokens = to_our_tokens([cayley_turn(n) for n in names])
    assert np.array_equal(apply_sequence(SOLVED, tokens, TABLE), to_ours(apply_cayley(TARGET, names)))


@pytest.mark.parametrize("seed", range(5))
def test_our_solutions_translate_to_cayley_names(seed):
    tokens = np.random.default_rng(seed).choice(standard_tokens(4), 40).tolist()
    names = to_cayley_names(our_turns(tokens))
    assert np.array_equal(to_ours(apply_cayley(TARGET, names)), apply_sequence(SOLVED, tokens, TABLE))
    # no longer than translating move by move: outer 1 or 2, wide 2 or 4
    assert len(names) <= sum((2 if "w" in t else 1) * (2 if t.endswith("2") else 1) for t in tokens)


@pytest.mark.parametrize("tokens, uqtm", [
    (["R"], 1), (["R2"], 2), (["Rw"], 2), (["Rw2"], 4), (["R", "L"], 2),
    (["R", "R'"], 0), (["R", "U", "U'", "R'"], 0), (["Rw", "R'"], 1), (["U", "D'"], 2),
])
def test_uqtm_length(tokens, uqtm):
    assert uqtm_length(our_turns(tokens)) == uqtm


@pytest.mark.parametrize("names, ours", [
    (["f0"], 1), (["f0", "f0"], 1), (["f0", "f0'"], 0), (["r1"], 2),
    (["r0", "r1", "r2", "r3"], 2),  # a whole-cube rotation: Rw Lw'
    (["d1", "d2"], 4),  # both middle layers: Dw Uw' D' U, our set has no slice turns
    (["f0", "f3"], 2),
])
def test_our_length(names, ours):
    assert our_length([cayley_turn(n) for n in names]) == ours


def test_every_net_turn_on_an_axis_is_reachable():
    for axis in "xyz":
        table = _shortest_on_axis(axis)
        assert len(table) == 4 ** len(LAYERS)
        assert max(len(tokens) for tokens in table.values()) <= 4

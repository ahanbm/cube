import numpy as np
import pytest

from cube_rl.bfs import (
    METRIC_TOKENS,
    NUM_STATES,
    canonicalize,
    decode,
    encode,
    exact_table,
    rotations,
)
from cube_rl.coords import cubie_centres, solved_state
from cube_rl.moves import apply_sequence, compose, move_table
from cube_rl.notation import parse_sequence

# Published 2x2 state counts by distance with one corner fixed (Jaap's Puzzle Page;
# Wikipedia, "Pocket Cube"). They come from an independent computation, so matching
# them also validates the N=2 move tables, which the JS fixture (3x3-only) cannot.
HTM_PUBLISHED = [1, 9, 54, 321, 1847, 9992, 50136, 227536, 870072, 1887748, 623800, 2644]
QTM_PUBLISHED = [1, 6, 27, 120, 534, 2256, 8969, 33058, 114149, 360508, 930588,
                 1350852, 782536, 90280, 276]


@pytest.fixture(scope="module")
def htm():
    return exact_table("htm")


def fixed_corner_scrambles(count, length, seed):
    table = move_table(2)
    tokens = METRIC_TOKENS["htm"]
    rng = np.random.default_rng(seed)
    return np.stack([
        apply_sequence(solved_state(2), [tokens[i] for i in rng.integers(len(tokens), size=length)], table)
        for _ in range(count)
    ])


def test_htm_histogram_matches_published_counts(htm):
    assert len(htm.keys) == NUM_STATES == 3_674_160
    assert htm.histogram() == HTM_PUBLISHED


def test_qtm_histogram_matches_published_counts():
    assert exact_table("qtm").histogram() == QTM_PUBLISHED


def test_keys_are_sorted_and_unique(htm):
    assert np.all(np.diff(htm.keys) > 0)


def test_encode_decode_roundtrip():
    states = fixed_corner_scrambles(50, 12, seed=1)
    assert np.array_equal(decode(encode(states)), states)


def test_distances_satisfy_bellman_consistency(htm):
    """Every unsolved state has a neighbour exactly one closer, and no neighbour is
    more than one move away. A table with any wrong entry would break this."""
    states, dists = htm.sample_uniform(2000, np.random.default_rng(2))
    table = move_table(2)
    perms = np.stack([table[t] for t in METRIC_TOKENS["htm"]])

    successors = states[:, perms].reshape(-1, 24)
    succ_dists = htm.distance(successors).reshape(len(states), -1).astype(int)
    dists = dists.astype(int)

    assert np.all(np.abs(succ_dists - dists[:, None]) <= 1)
    unsolved = dists > 0
    assert np.all(succ_dists[unsolved].min(axis=1) == dists[unsolved] - 1)


def test_rotations_form_a_closed_group_of_24():
    rots = rotations()
    members = {r.tobytes() for r in rots}
    assert len(members) == 24
    for a in rots:
        for b in rots:
            assert compose(a, b).tobytes() in members


def test_canonicalize_undoes_every_whole_cube_rotation():
    state = fixed_corner_scrambles(1, 10, seed=3)[0]
    for rotation in rotations():
        assert np.array_equal(canonicalize(state[rotation]), state)
        assert np.array_equal(canonicalize(solved_state(2)[rotation]), solved_state(2))


def test_fixed_corner_states_are_already_canonical():
    states = fixed_corner_scrambles(100, 15, seed=4)
    assert np.array_equal(canonicalize(states), states)


@pytest.mark.parametrize(
    "sequence,expected",
    [("", 0), ("U D'", 0), ("R L'", 0), ("F B'", 0),   # whole-cube rotations of a 2x2
     ("D", 1), ("L2", 1), ("B'", 1), ("R U", 2), ("L B", 2), ("U U'", 0)],
)
def test_distance_of_states_built_with_all_18_moves(htm, sequence, expected):
    state = apply_sequence(solved_state(2), parse_sequence(sequence), move_table(2))
    assert int(htm.distance(state)[0]) == expected


def test_distance_never_exceeds_scramble_length(htm):
    table = move_table(2)
    rng = np.random.default_rng(5)
    for length in range(12):
        states = np.stack([
            apply_sequence(solved_state(2), [table.tokens[i] for i in rng.integers(18, size=length)], table)
            for _ in range(50)
        ])
        assert htm.distance(states).max() <= length


def test_twisted_corner_is_rejected(htm):
    corner = np.flatnonzero((cubie_centres(2) == (1, 1, 1)).all(axis=1))
    state = solved_state(2).copy()
    state[corner] = state[np.roll(corner, 1)]
    with pytest.raises(ValueError, match="legal"):
        htm.distance(state)


def test_state_without_the_reference_corner_is_rejected(htm):
    with pytest.raises(ValueError, match="legal"):
        htm.distance(np.zeros(24, dtype=np.uint8))


def test_sampling_by_distance_returns_what_it_claims(htm):
    states, dists = htm.sample(5, np.random.default_rng(6))
    assert np.bincount(dists).tolist() == [0] + [5] * 11
    assert np.array_equal(htm.distance(states), dists)


def test_uniform_sampling_returns_what_it_claims(htm):
    states, dists = htm.sample_uniform(500, np.random.default_rng(7))
    assert np.array_equal(htm.distance(states), dists)

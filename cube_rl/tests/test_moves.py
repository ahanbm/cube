import numpy as np
import pytest

from cube_rl.coords import num_stickers, solved_state
from cube_rl.moves import (
    SUFFIX_QUARTERS,
    apply_sequence,
    compose,
    face_move_permutation,
    move_permutation,
    move_table,
)
from cube_rl.notation import inverse_sequence, inverse_token, parse_sequence

SIZES = [2, 3, 4]

# 20-move superflip: every edge flipped in place, corners and centres untouched.
SUPERFLIP = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"


def identity(n):
    return np.arange(num_stickers(n), dtype=np.int32)


@pytest.mark.parametrize("n", SIZES)
def test_every_move_is_a_bijection(n):
    table = move_table(n)
    for token in table.tokens:
        assert sorted(table[token].tolist()) == list(range(num_stickers(n))), token


@pytest.mark.parametrize("n", SIZES)
def test_move_composed_with_its_inverse_is_identity(n):
    table = move_table(n)
    for token in table.tokens:
        both = compose(table[token], table[inverse_token(token)])
        assert np.array_equal(both, identity(n)), token


@pytest.mark.parametrize("n", SIZES)
def test_turn_orders(n):
    table = move_table(n)
    for token in table.tokens:
        expected = 2 if token.endswith("2") else 4
        perm = identity(n)
        for turn in range(1, expected + 1):
            perm = compose(perm, table[token])
            solved = np.array_equal(perm, identity(n))
            assert solved == (turn == expected), f"{token} had order {turn}"


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("a,b", [("R", "L"), ("U", "D"), ("F", "B")])
def test_opposite_face_moves_commute(n, a, b):
    table = move_table(n)
    assert np.array_equal(
        compose(table[a], table[b]), compose(table[b], table[a])
    ), f"{a} and {b} do not commute"


@pytest.mark.parametrize("n", SIZES)
def test_sexy_move_has_order_six(n):
    table = move_table(n)
    sequence = parse_sequence("R U R' U'")
    state = solved_state(n)
    for repeat in range(1, 7):
        state = apply_sequence(state, sequence, table)
        assert np.array_equal(state, solved_state(n)) == (repeat == 6), repeat


@pytest.mark.parametrize("n", SIZES)
def test_moves_preserve_the_sticker_multiset(n):
    table = move_table(n)
    expected = np.bincount(solved_state(n), minlength=6)
    rng = np.random.default_rng(0xC0FFEE + n)
    state = solved_state(n)
    for _ in range(500):
        state = state[table.perm[rng.integers(len(table.tokens))]]
        assert np.array_equal(np.bincount(state, minlength=6), expected)


@pytest.mark.parametrize("n", SIZES)
def test_long_random_walk_undoes_exactly(n):
    table = move_table(n)
    rng = np.random.default_rng(1234 + n)
    sequence = [table.tokens[i] for i in rng.integers(len(table.tokens), size=1000)]

    scrambled = apply_sequence(solved_state(n), sequence, table)
    assert not np.array_equal(scrambled, solved_state(n))

    restored = apply_sequence(scrambled, inverse_sequence(sequence), table)
    assert np.array_equal(restored, solved_state(n))


@pytest.mark.parametrize("n", SIZES)
def test_double_and_prime_match_composition_of_the_quarter_turn(n):
    """X2 and X' are generated directly at turns=2,3, so this is an independent check."""
    table = move_table(n)
    for token in table.tokens:
        if not token.endswith(("'", "2")):
            continue
        base = token.rstrip("'2")
        repeats = SUFFIX_QUARTERS[token[len(base):]]
        composed = identity(n)
        for _ in range(repeats):
            composed = compose(composed, table[base])
        assert np.array_equal(composed, table[token]), token


def test_superflip_flips_every_edge_and_nothing_else():
    table = move_table(3)
    state = apply_sequence(solved_state(3), parse_sequence(SUPERFLIP), table)
    solved = solved_state(3)

    assert not np.array_equal(state, solved)

    corners_and_centres = [0, 2, 4, 6, 8]
    edges = [1, 3, 5, 7]
    for face in range(6):
        block, solved_block = state[face * 9:(face + 1) * 9], solved[face * 9:(face + 1) * 9]
        assert np.array_equal(block[corners_and_centres], solved_block[corners_and_centres])
        assert not np.any(block[edges] == solved_block[edges])

    twice = apply_sequence(state, parse_sequence(SUPERFLIP), table)
    assert np.array_equal(twice, solved), "superflip must be an involution"


@pytest.mark.parametrize("face", ["U", "D", "L", "R", "F", "B"])
def test_wide_move_is_outer_turn_times_inner_slice(face):
    """Uw == U . (inner slice), with the slice built independently from raw geometry."""
    n = 4
    table = move_table(n)
    axis, side = {"U": ("y", 1), "D": ("y", -1), "L": ("x", -1),
                  "R": ("x", 1), "F": ("z", 1), "B": ("z", -1)}[face]

    inner_layer = (n - 3) if side > 0 else -(n - 3)
    slice_perm = move_permutation(n, axis, (inner_layer,), 1 if side > 0 else -1)
    outer_perm = face_move_permutation(n, face, quarters=1, width=1)

    assert np.array_equal(compose(outer_perm, slice_perm), table[f"{face}w"])


@pytest.mark.parametrize("n", SIZES)
def test_cache_roundtrip_matches_fresh_build(n):
    cached = move_table(n)
    fresh = move_table.__wrapped__(n, use_cache=False)
    assert cached.tokens == fresh.tokens
    assert np.array_equal(cached.perm, fresh.perm)

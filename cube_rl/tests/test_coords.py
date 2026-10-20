import numpy as np
import pytest

from cube_rl.coords import (
    FACE_ORDER,
    cubie_centres,
    enumerate_stickers,
    ladder,
    num_stickers,
    solved_state,
    sticker_index,
)

SIZES = [2, 3, 4]


@pytest.mark.parametrize("n", SIZES)
def test_ladder_is_odd_integer_rungs(n):
    rungs = ladder(n)
    assert len(rungs) == n
    assert np.all(np.diff(rungs) == 2)
    assert rungs[0] == -(n - 1)
    assert rungs[-1] == n - 1


def test_ladder_matches_js_coords_scaled():
    assert ladder(3).tolist() == [-2, 0, 2]


@pytest.mark.parametrize("n", SIZES)
def test_sticker_enumeration_is_a_bijection(n):
    positions, normals = enumerate_stickers(n)
    indices = [sticker_index(positions[i], normals[i], n) for i in range(num_stickers(n))]
    assert sorted(indices) == list(range(num_stickers(n)))


@pytest.mark.parametrize("n", SIZES)
def test_each_face_owns_a_contiguous_block(n):
    _, normals = enumerate_stickers(n)
    for face_id in range(6):
        block = normals[face_id * n * n : (face_id + 1) * n * n]
        assert np.all(block == block[0]), f"face {FACE_ORDER[face_id]} block is not one normal"


@pytest.mark.parametrize("n", SIZES)
def test_cubie_centres_sit_on_the_ladder(n):
    centres = cubie_centres(n)
    assert np.isin(centres, ladder(n)).all()


@pytest.mark.parametrize("n", SIZES)
def test_solved_state_is_six_equal_colour_blocks(n):
    state = solved_state(n)
    assert state.shape == (num_stickers(n),)
    assert state.dtype == np.uint8
    assert np.bincount(state, minlength=6).tolist() == [n * n] * 6


def test_rejects_degenerate_size():
    with pytest.raises(ValueError):
        ladder(1)

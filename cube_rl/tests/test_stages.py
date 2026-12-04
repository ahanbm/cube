import numpy as np
import pytest

from cube_rl import stages as S
from cube_rl.coords import enumerate_stickers, solved_state
from cube_rl.moves import apply_sequence, move_table
from cube_rl.notation import outer_tokens, parse_sequence

SOLVED = solved_state(4)


def play(sequence, state=SOLVED):
    tokens = parse_sequence(sequence) if isinstance(sequence, str) else sequence
    return apply_sequence(state, tokens, move_table(4))


def outer_scramble(rng, length=25):
    tokens = outer_tokens(4)
    return [tokens[i] for i in rng.integers(len(tokens), size=length)]


def reduced_with(rng, oll: bool, pll: bool):
    """A scrambled reduced 4x4 carrying exactly the requested parities."""
    state = play(outer_scramble(rng))
    if oll:
        state = play(S.OLL_PARITY_ALG, state)
    if pll:
        state = play(S.PLL_PARITY_ALG, state)
    return play(outer_scramble(rng), state)


# --- sticker classes ---------------------------------------------------------

def test_sticker_classes_partition_the_cube():
    groups = [S.center_indices(), S.wing_indices(), S.corner_indices()]
    assert [len(g) for g in groups] == [24, 48, 24]
    assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(96))


def test_wing_partners_pair_up_on_the_same_face():
    partners = S.wing_partners()
    wings = S.wing_indices()
    position = {w: k for k, w in enumerate(wings)}
    _, normals = enumerate_stickers(4)
    for k, w in enumerate(wings):
        p = partners[k]
        assert p != w
        assert partners[position[p]] == w
        assert np.array_equal(normals[p], normals[w])


def test_valid_layouts_are_the_24_orientations_of_a_real_cube():
    layouts = S.valid_layouts()
    assert len({tuple(l) for l in layouts}) == 24
    opposite = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
    for layout in layouts:
        for face_a, face_b in [(0, 1), (2, 3), (4, 5)]:
            assert opposite[int(layout[face_a])] == int(layout[face_b])


# --- goal checks ---------------------------------------------------------------

def test_solved_cube_passes_every_check():
    assert S.centers_solved(SOLVED) and S.edges_paired(SOLVED) and S.is_reduced(SOLVED)


def test_checks_hold_in_every_orientation():
    for rotation in S.whole_cube_rotations(4):
        assert S.is_reduced(SOLVED[rotation])


def test_whole_cube_rotation_by_wide_moves_stays_reduced_without_parity():
    state = play("Uw Dw'")  # all four layers turn together: a whole-cube y rotation
    assert not np.array_equal(state, SOLVED)
    assert any(np.array_equal(state, SOLVED[r]) for r in S.whole_cube_rotations(4))
    assert S.is_reduced(state)
    oll, pll = S.parity(state)  # exercises re-orienting a rotated colour layout
    assert not oll[0] and not pll[0]


def test_mirror_image_colour_layout_is_rejected():
    state = SOLVED.copy()
    centers = S.center_indices().reshape(6, 4)
    state[centers[2]], state[centers[3]] = 3, 2  # swap L and R center colours
    assert not S.centers_solved(state)


def test_outer_turns_keep_a_cube_reduced():
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert S.is_reduced(play(outer_scramble(rng)))


@pytest.mark.parametrize("sequence", ["Uw", "Rw'", "Fw2", "Rw R'"])
def test_wide_and_slice_turns_break_both_stages(sequence):
    state = play(sequence)
    assert not S.centers_solved(state)
    assert not S.edges_paired(state)


def test_stage_views_have_the_planned_sizes():
    batch = np.stack([SOLVED, play("Uw R")])
    assert S.center_view(batch).shape == (2, 24)
    assert S.edge_view(batch).shape == (2, 72)


# --- reduction to a 3x3 --------------------------------------------------------

def test_reduced_4x4_matches_the_3x3_engine_move_for_move():
    rng = np.random.default_rng(1)
    for _ in range(50):
        tokens = outer_scramble(rng)
        assert np.array_equal(S.to_3x3(play(tokens)), apply_sequence(solved_state(3), tokens, move_table(3)))


# --- parity --------------------------------------------------------------------

def test_parity_algorithms_toggle_only_their_own_flag():
    for alg, expected in [(S.OLL_PARITY_ALG, (True, False)), (S.PLL_PARITY_ALG, (False, True))]:
        state = play(alg)
        assert S.is_reduced(state)
        oll, pll = S.parity(state)
        assert (bool(oll[0]), bool(pll[0])) == expected


def test_oll_parity_algorithm_flips_uf_keeps_reduction_and_toggles_only_oll():
    """What fix_parity relies on. The sequence also moves other last-layer pieces,
    which the 3x3 stage solves, so those are not pinned here."""
    from cube_rl.coords import cubie_centres

    state = play(S.OLL_PARITY_ALG)
    centres = cubie_centres(4)
    uf_wings = [i for i in range(96) if abs(centres[i][0]) == 1 and tuple(centres[i][1:]) == (3, 3)]
    u_face, f_face = int(SOLVED[uf_wings[0]]), int(SOLVED[uf_wings[-1]])
    assert len(uf_wings) == 4 and {u_face, f_face} == {0, 4}
    # each UF wing sticker now shows the other face's colour: the edge is flipped in place
    assert all(int(state[i]) == (f_face if SOLVED[i] == u_face else u_face) for i in uf_wings)
    assert S.is_reduced(state)
    assert np.array_equal(state[S.center_indices()], SOLVED[S.center_indices()])
    assert [bool(f[0]) for f in S.parity(state)] == [True, False]


@pytest.mark.parametrize("oll,pll", [(False, False), (True, False), (False, True), (True, True)])
def test_parity_is_detected_in_scrambled_reduced_cubes(oll, pll):
    rng = np.random.default_rng(int(oll) * 2 + int(pll))
    states = np.stack([reduced_with(rng, oll, pll) for _ in range(20)])
    got_oll, got_pll = S.parity(states)
    assert got_oll.tolist() == [oll] * 20
    assert got_pll.tolist() == [pll] * 20


def test_parity_rejects_unreduced_states():
    with pytest.raises(ValueError, match="reduced"):
        S.parity(play("Uw"))


@pytest.mark.parametrize("oll,pll", [(False, False), (True, False), (False, True), (True, True)])
def test_fix_parity_leaves_a_solvable_reduced_cube(oll, pll):
    rng = np.random.default_rng(10 + int(oll) * 2 + int(pll))
    for _ in range(10):
        state = reduced_with(rng, oll, pll)
        fixed, moves = S.fix_parity(state)
        assert S.is_reduced(fixed)
        assert [bool(f[0]) for f in S.parity(fixed)] == [False, False]
        assert np.array_equal(play(moves, state), fixed)
        assert (len(moves) > 0) == (oll or pll)


# --- stage 2 start states --------------------------------------------------------

@pytest.mark.parametrize("macro", S.CENTER_PRESERVING_MACROS)
def test_macros_leave_every_center_in_place_and_split_edges(macro):
    state = play(macro)
    assert np.array_equal(S.center_view(state), S.center_view(SOLVED))
    assert not S.edges_paired(state)


def test_stage2_starts_have_solved_centers_and_mostly_unpaired_edges():
    states = S.stage2_starts(500, 40, np.random.default_rng(3))
    assert states.shape == (500, 96)
    assert S.centers_solved(states).all()
    assert (~S.edges_paired(states)).mean() > 0.95
    assert len({s.tobytes() for s in states}) == 500


def test_stage2_starts_are_reproducible():
    a = S.stage2_starts(20, 30, np.random.default_rng(4))
    b = S.stage2_starts(20, 30, np.random.default_rng(4))
    assert np.array_equal(a, b)


# --- torch -----------------------------------------------------------------------

torch = pytest.importorskip("torch")
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_goal_checks_agree_between_numpy_and_torch(device):
    rng = np.random.default_rng(2)
    states = np.stack(
        [SOLVED, play("Uw"), play("Rw R'"), reduced_with(rng, True, True)]
        + [play(outer_scramble(rng)) for _ in range(4)]
    )
    tensor = torch.as_tensor(states, device=device)
    for check in (S.centers_solved, S.edges_paired, S.is_reduced):
        assert check(tensor).cpu().numpy().tolist() == check(states).tolist()


# --- edge sub-stage goals --------------------------------------------------------------

def test_edge_wing_groups_cover_every_wing_once():
    groups = S.edge_wing_groups()
    assert groups.shape == (12, 4)
    assert sorted(groups.ravel().tolist()) == sorted(S.wing_indices().tolist())


def test_solved_cube_has_twelve_paired_edges_and_meets_every_target():
    assert int(S.paired_edge_count(SOLVED)) == 12
    for k in range(13):
        assert S.edges_at_least(k)(SOLVED)


def test_one_slice_turn_unpairs_exactly_four_edges():
    # r = Rw R' moves one wing of each of the four edges around the R slice.
    assert int(S.paired_edge_count(play("Rw R'"))) == 8


def test_paired_edge_count_agrees_with_edges_paired_and_torch():
    torch = pytest.importorskip("torch")
    states = S.stage2_starts(200, 30, np.random.default_rng(3))
    count = S.paired_edge_count(states)
    assert ((count == 12) == S.edges_paired(states)).all()
    assert (S.paired_edge_count(torch.as_tensor(states)).numpy() == count).all()
    assert (S.edges_at_least(12)(states) == S.is_reduced(states)).all()
    assert (S.edges_at_least(4)(states) == (S.centers_solved(states) & (count >= 4))).all()


def test_edges_at_least_needs_solved_centers():
    assert not S.edges_at_least(0)(play("Uw"))


def test_edges_at_least_rejects_out_of_range_targets():
    with pytest.raises(ValueError):
        S.edges_at_least(13)

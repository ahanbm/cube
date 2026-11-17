import itertools

import pytest

torch = pytest.importorskip("torch")

from cube_rl.engine import CubeEngine  # noqa: E402
from cube_rl.moves import compose, standard_tokens  # noqa: E402
from cube_rl.notation import outer_tokens  # noqa: E402
from cube_rl.pruning import (  # noqa: E402
    canonical,
    closed_under_rotation,
    commuting_prune_mask,
    rotation_perms,
)
from cube_rl.search import bwas  # noqa: E402


def rows(states):
    return {row.numpy().tobytes() for row in states}


def reachable(engine, depth, mask=None):
    """Every state reachable in at most `depth` moves, optionally under a prune mask."""
    found = rows(engine.solved(1))
    for length in range(1, depth + 1):
        for seq in itertools.product(range(engine.num_moves), repeat=length):
            if mask is not None and not all(
                mask[a, b] for a, b in zip((-1,) + seq[:-1], seq)
            ):
                continue
            state = engine.solved(1)
            for move in seq:
                state = state.index_select(1, engine.perm[move])
            found |= rows(state)
    return found


# --- commuting-move pruning ------------------------------------------------------


def test_prune_mask_rules_3x3():
    tokens = standard_tokens(3)
    mask = commuting_prune_mask(tokens)
    allowed = lambda a, b: bool(mask[tokens.index(a), tokens.index(b)])  # noqa: E731

    assert mask[-1].all(), "the start state allows every move"
    for face in "UDLRFB":
        for a, b in itertools.product([face, face + "'", face + "2"], repeat=2):
            assert not allowed(a, b), f"{a} then {b} merges into one turn"
    for x, y in [("U", "D"), ("L", "R"), ("F", "B")]:
        assert allowed(x, y) != allowed(y, x), f"exactly one order of {x} and {y}"
    for a, b in [("U", "R"), ("R", "U"), ("F", "L2"), ("B'", "D")]:
        assert allowed(a, b), "turns on different axes never commute"


def test_prune_mask_includes_wide_turns_on_4x4():
    tokens = standard_tokens(4)
    mask = commuting_prune_mask(tokens)
    allowed = lambda a, b: bool(mask[tokens.index(a), tokens.index(b)])  # noqa: E731
    # R, Rw, L and Lw all turn about x, so they commute with each other
    for a, b in itertools.combinations(["R", "Rw", "L", "Lw"], 2):
        assert allowed(a, b) != allowed(b, a)
    assert not allowed("Rw", "Rw'")
    assert allowed("Rw", "U") and allowed("U", "Rw")


@pytest.mark.parametrize("n, depth", [(2, 3), (3, 3), (4, 2)])
def test_pruning_reaches_every_state(n, depth):
    # Pruning is only safe if it never cuts a state off: everything reachable in
    # `depth` moves must stay reachable in `depth` pruned moves.
    engine = CubeEngine(n, device="cpu")
    mask = commuting_prune_mask(engine.tokens)
    assert reachable(engine, depth, mask) == reachable(engine, depth)


def test_pruned_3x3_sequence_counts():
    # Canonical 3x3 sequences number 18, 243, 3240 at lengths 1-3 (vs 18^n),
    # which tends to about 13.35 choices per move.
    mask = commuting_prune_mask(standard_tokens(3))
    counts = []
    for length in (1, 2, 3):
        counts.append(sum(
            all(bool(mask[a, b]) for a, b in zip((-1,) + seq[:-1], seq))
            for seq in itertools.product(range(18), repeat=length)
        ))
    assert counts == [18, 243, 3240]


# --- whole-cube rotations --------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 4])
def test_rotations_form_a_group_of_24(n):
    perms = rotation_perms(n)
    keys = {p.tobytes() for p in perms}
    assert len(keys) == 24
    assert (perms[0] == range(perms.shape[1])).all(), "identity first"
    for a, b in itertools.product(perms, repeat=2):
        assert compose(a, b).tobytes() in keys, "closed under composition"


@pytest.mark.parametrize("n", [2, 3, 4])
def test_every_rotation_of_solved_is_a_goal(n):
    engine = CubeEngine(n, device="cpu")
    rotated = engine.solved(1)[0][torch.tensor(rotation_perms(n), dtype=torch.long)]
    assert engine.is_goal(rotated).all()
    assert len(rows(rotated)) == 24, "colours land on different faces in each"


@pytest.mark.parametrize("n", [2, 3, 4])
def test_move_sets_closed_under_rotation(n):
    assert closed_under_rotation(n, tuple(standard_tokens(n)))
    assert closed_under_rotation(n, tuple(outer_tokens(n)))
    assert not closed_under_rotation(n, ("U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2"))


@pytest.mark.parametrize("n", [2, 3, 4])
def test_canonical_is_the_same_for_every_rotation(n):
    engine = CubeEngine(n, device="cpu")
    rotations = torch.tensor(rotation_perms(n), dtype=torch.long)
    generator = torch.Generator().manual_seed(0)
    states, _ = engine.random_scrambles(20, 20, min_depth=10, generator=generator)
    expected = canonical(states, rotations)
    for perm in rotations:
        assert torch.equal(canonical(states[:, perm], rotations), expected)
    # and it is one of the state's own rotations, not some other state
    for state, canon in zip(states, expected):
        assert canon.numpy().tobytes() in rows(state[rotations])


def test_canonical_merges_rotations_reached_by_moves():
    # On a 2x2, U D' turns the whole cube: the same physical state, held differently
    engine = CubeEngine(2, device="cpu")
    rotations = torch.tensor(rotation_perms(2), dtype=torch.long)
    solved = engine.solved(1)
    turned = engine.apply_sequence(solved, ["U", "D'"])
    assert not torch.equal(turned, solved)
    assert torch.equal(canonical(turned, rotations), canonical(solved, rotations))


def test_canonical_separates_states_that_are_not_rotations():
    # R and U are different physical states: rotating R's cube so the turned face
    # is on top moves the colours too, so it is not the U state
    engine = CubeEngine(3, device="cpu")
    rotations = torch.tensor(rotation_perms(3), dtype=torch.long)
    keys = [canonical(engine.apply_sequence(engine.solved(1), [t]), rotations)
            for t in ("R", "U", "R2")]
    assert not torch.equal(keys[0], keys[1])
    assert not torch.equal(keys[0], keys[2])


def test_2x2_canonical_counts_match_known_distance_distribution():
    # Up to rotation the 2x2 has 1, 9, 54, 321, 1847, 9992 states at distance
    # 0-5 (half-turn metric). Raw sticker states over-count by up to 24x.
    engine = CubeEngine(2, device="cpu")
    rotations = torch.tensor(rotation_perms(2), dtype=torch.long)
    frontier = engine.solved(1)
    seen = rows(canonical(frontier, rotations))
    counts = [1]
    for _ in range(5):
        children = engine.expand(frontier).reshape(-1, engine.num_stickers)
        canon = canonical(children, rotations)
        fresh = []
        for child, key in zip(children, canon.numpy()):
            key = key.tobytes()
            if key not in seen:
                seen.add(key)
                fresh.append(child)
        frontier = torch.stack(fresh)
        counts.append(len(fresh))
    assert counts == [1, 9, 54, 321, 1847, 9992]


# --- in the search ---------------------------------------------------------------


def test_pruning_and_rotations_shrink_the_search():
    engine = CubeEngine(2, device="cpu")
    start = engine.apply_sequence(engine.solved(1), "R U F' R2".split())
    runs = {}
    for prune, rotations in [(False, False), (True, False), (False, True), (True, True)]:
        result = bwas(engine, start, prune=prune, rotations=rotations)
        assert result.solved and result.length == 4
        runs[prune, rotations] = result
    # With h=0 every pruned move reaches a state already stored at no greater g,
    # so pruning leaves the stored nodes alone and saves per-successor work.
    assert runs[True, False].nodes_generated == runs[False, False].nodes_generated
    assert runs[True, False].successors_considered < runs[False, False].successors_considered
    # Treating rotations as one state shrinks the space the search walks through.
    assert runs[False, True].nodes_generated < runs[False, False].nodes_generated / 4


def test_rotations_let_h0_solve_a_6_move_scramble():
    engine = CubeEngine(2, device="cpu")
    start = engine.apply_sequence(engine.solved(1), "R U F' R2 U' F".split())
    assert not bwas(engine, start, rotations=False, max_nodes=100_000).solved
    result = bwas(engine, start, max_nodes=100_000)
    assert result.solved and result.length == 6


def test_rotations_default_off_for_custom_goal():
    engine = CubeEngine(2, device="cpu")

    def u_face_done(states):
        u = states[:, :4]
        return (u == u[:, :1]).all(dim=1)

    start = engine.apply_sequence(engine.solved(1), "R U F' R2".split())
    auto = bwas(engine, start, goal=u_face_done)
    off = bwas(engine, start, goal=u_face_done, rotations=False)
    assert auto.path == off.path and auto.nodes_generated == off.nodes_generated


def test_rotations_refused_for_move_set_rotations_break():
    engine = CubeEngine(2, tokens=["U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2"], device="cpu")
    start = engine.apply_sequence(engine.solved(1), ["R"])
    assert bwas(engine, start).solved  # default quietly leaves rotations off
    with pytest.raises(ValueError):
        bwas(engine, start, rotations=True)

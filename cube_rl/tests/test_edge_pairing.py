import numpy as np
import pytest
import torch

from cube_rl import edge_pairing as ep
from cube_rl import stages
from cube_rl.coords import solved_state
from cube_rl.moves import apply_sequence, move_table
from cube_rl.staged import SearchSettings, StagedSolver, add_solver_arguments, solver_from_args


@pytest.fixture(scope="module")
def pairer():
    return ep.EdgePairer("cpu", setup_depth=2)


def test_invert_undoes_a_sequence():
    tokens = ["Uw", "R", "U'", "F2", "Dw'"]
    state = apply_sequence(solved_state(4), tokens + ep.invert(tokens), move_table(4))
    assert np.array_equal(state, solved_state(4))


def test_simplify_merges_adjacent_turns_of_one_layer():
    assert ep.simplify(["Dw", "Dw", "R", "R'", "U", "U2", "F"]) == ["Dw2", "U'", "F"]
    tokens = ["R", "U", "U", "U", "U", "R'"]
    assert ep.simplify(tokens) == []


def test_library_keeps_centers_and_has_inverses():
    library = ep.algorithm_library()
    assert len(library) > 100
    perms = {ep.sequence_perm(a).tobytes() for a in library}
    solved = solved_state(4)
    for alg in library:
        assert stages.centers_solved(solved[ep.sequence_perm(alg)])
        assert ep.sequence_perm(ep.invert(list(alg))).tobytes() in perms


def test_library_includes_every_orientation_of_a_base_alg():
    perms = {ep.sequence_perm(a).tobytes() for a in ep.algorithm_library()}
    base = ep.sequence_perm("Uw R U R' Uw'".split())
    rotations = stages.whole_cube_rotations(4).astype(np.int64)
    for rotation in rotations:
        seen_rotated = np.argsort(rotation)[base][rotation]   # R^-1, then the alg, then R
        assert seen_rotated.tobytes() in perms
    assert len({(np.argsort(r)[base][r]).tobytes() for r in rotations}) == 24


def test_setup_sequences_are_outer_turns_without_redundancy():
    assert ep.setup_sequences(0) == ((),)
    assert len(ep.setup_sequences(1)) == 19
    for seq in ep.setup_sequences(3):
        assert all("w" not in t for t in seq)
        for a, b in zip(seq, seq[1:]):
            assert a[0] != b[0]
    perms = {ep.sequence_perm(s).tobytes() for s in ep.setup_sequences(2)}
    assert len(perms) == len(ep.setup_sequences(2))


def test_pairs_scrambled_edges_and_the_path_replays(pairer):
    states = stages.stage2_starts(4, 300, np.random.default_rng(3))
    for state in states:
        result = pairer.pair(state)
        assert result.solved
        end = apply_sequence(state, result.path, move_table(4))
        assert stages.is_reduced(end)
        assert set(result.path) <= set(move_table(4).tokens)


def test_reduced_state_needs_no_moves(pairer):
    result = pairer.pair(solved_state(4))
    assert result.solved and result.path == [] and result.rounds == 0


def test_flipped_edge_counts_as_paired(pairer):
    # Swapping an edge's two wings (OLL parity) leaves it looking paired; the parity
    # stage, not the pairer, deals with it.
    state = apply_sequence(solved_state(4), stages.parse_sequence(stages.OLL_PARITY_ALG), move_table(4))
    assert stages.is_reduced(state)
    assert stages.parity(state[None])[0][0]
    assert pairer.pair(state).path == []


def test_needs_solved_centers(pairer):
    state = apply_sequence(solved_state(4), ["Rw"], move_table(4))
    with pytest.raises(ValueError, match="solved centers"):
        pairer.pair(state)


def test_staged_solver_uses_the_pairer():
    # The hand-written finish heuristic can't solve the 3x3 the pairer leaves behind,
    # so give it a tiny budget and check the stages up to edges.
    solver = StagedSolver(device="cpu", edge_pairer=ep.EdgePairer("cpu", setup_depth=1),
                          finish_settings=SearchSettings(max_nodes=1000))
    state = apply_sequence(solved_state(4), "Rw U".split(), move_table(4))
    result = solver.solve(state)
    assert [s.name for s in result.stages] == ["centers", "edges", "parity", "finish"]
    centers, edges = result.stages[:2]
    assert centers.solved and edges.solved
    reduced = apply_sequence(state, centers.path + edges.path, move_table(4))
    assert stages.is_reduced(reduced)


def test_cli_selects_the_pairer():
    import argparse
    parser = argparse.ArgumentParser()
    add_solver_arguments(parser)
    args = parser.parse_args(["--edges-method", "pairer", "--pairer-setup-depth", "1",
                              "--edge-targets", "4", "12"])
    solver = solver_from_args(args)
    assert isinstance(solver.edge_pairer, ep.EdgePairer)
    assert solver.edge_targets == (12,)

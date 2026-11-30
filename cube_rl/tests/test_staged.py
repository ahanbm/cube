import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cube_rl import stages  # noqa: E402
from cube_rl.coords import solved_state  # noqa: E402
from cube_rl.davi import DaviConfig, DaviTrainer  # noqa: E402
from cube_rl.moves import apply_sequence, move_table  # noqa: E402
from cube_rl.notation import parse_sequence  # noqa: E402
from cube_rl.staged import (  # noqa: E402
    SearchSettings, StagedSolver, centers_heuristic, edges_heuristic,
)

SOLVED = solved_state(4)


@pytest.fixture(scope="module")
def solver():
    return StagedSolver("cpu", settings=SearchSettings(time_limit=30))


def play(sequence, state=SOLVED):
    tokens = parse_sequence(sequence) if isinstance(sequence, str) else sequence
    return apply_sequence(state, tokens, move_table(4))


def assert_solves(solver, state):
    result = solver.solve(state)
    assert result.solved, f"failed at {result.failed_stage}"
    assert stages.is_reduced(play(result.path, state))
    finished = torch.as_tensor(play(result.path, state))[None]
    assert bool(solver.engine4.is_goal(finished)[0]), "replayed path does not solve the cube"
    return result


# --- heuristics ------------------------------------------------------------------

def test_stage_heuristics_are_zero_at_their_goals(solver):
    h1, h2 = centers_heuristic(solver.engine4), edges_heuristic(solver.engine4)
    batch = torch.as_tensor(np.stack([SOLVED, play("Uw Dw'")]))  # solved, and a rotation of it
    assert h1(batch).tolist() == [0.0, 0.0]
    assert h2(batch).tolist() == [0.0, 0.0]


def test_stage_heuristics_see_what_each_stage_has_left(solver):
    h1, h2 = centers_heuristic(solver.engine4), edges_heuristic(solver.engine4)
    centers_broken = torch.as_tensor(play("Uw"))[None]
    only_edges_broken = torch.as_tensor(play(stages.CENTER_PRESERVING_MACROS[0]))[None]
    assert float(h1(centers_broken)[0]) > 0
    assert float(h1(only_edges_broken)[0]) == 0
    assert float(h2(only_edges_broken)[0]) > 0


# --- solving -----------------------------------------------------------------------

def test_solved_cube_needs_no_moves(solver):
    result = solver.solve(SOLVED)
    assert result.solved and result.path == []
    assert [s.name for s in result.stages] == ["centers", "edges", "parity", "finish"]


@pytest.mark.parametrize("seed", range(6))
def test_shallow_scrambles_are_solved_and_replay(solver, seed):
    # Depth 3 keeps this a plumbing test: the hand-written centers heuristic is too
    # flat to guarantee deeper scrambles within the node budget.
    generator = torch.Generator().manual_seed(seed)
    states, _ = solver.engine4.random_scrambles(1, 3, min_depth=3, generator=generator)
    assert_solves(solver, states[0].numpy())


def test_parity_stage_runs_when_the_reduced_cube_needs_it(solver):
    result = assert_solves(solver, play(stages.OLL_PARITY_ALG))
    by_name = {s.name: s for s in result.stages}
    assert by_name["centers"].path == [] and by_name["edges"].path == []
    assert by_name["parity"].path == parse_sequence(stages.OLL_PARITY_ALG)


def test_a_failing_stage_is_reported_not_raised():
    tight = StagedSolver("cpu", settings=SearchSettings(max_nodes=50, time_limit=10))
    generator = torch.Generator().manual_seed(0)
    states, _ = tight.engine4.random_scrambles(1, 10, min_depth=10, generator=generator)
    result = tight.solve(states[0].numpy())
    assert not result.solved
    assert result.failed_stage == "centers"
    assert result.path == []


# --- finish stage from a checkpoint ----------------------------------------------------

def tiny_checkpoint(tmp_path, n, stage=None):
    name = f"n{n}" + (f"_{stage}" if stage else "")
    trainer = DaviTrainer(DaviConfig(
        n=n, stage=stage, device="cpu", batch_size=8, hidden1=16, hidden2=8, num_blocks=1,
        eval_interval=0, eval_per_depth=1, checkpoint_interval=0, run_dir=str(tmp_path / name),
    ))
    return trainer.save_checkpoint()


def test_finish_stage_can_use_a_3x3_checkpoint(tmp_path):
    solver = StagedSolver.with_finish_checkpoint(tiny_checkpoint(tmp_path, 3), "cpu")
    assert_solves(solver, play("R U"))


def test_finish_checkpoint_must_be_a_3x3(tmp_path):
    with pytest.raises(ValueError, match="3x3"):
        StagedSolver.with_finish_checkpoint(tiny_checkpoint(tmp_path, 2), "cpu")


def test_centers_stage_can_use_a_stage1_checkpoint(tmp_path):
    solver = StagedSolver.from_checkpoints(
        centers=tiny_checkpoint(tmp_path, 4, stage="centers"), device="cpu"
    )
    assert_solves(solver, play("Rw U"))


def test_centers_checkpoint_must_be_stage1(tmp_path):
    with pytest.raises(ValueError, match="centers"):
        StagedSolver.from_checkpoints(centers=tiny_checkpoint(tmp_path, 4), device="cpu")


def test_edges_stage_can_use_a_stage2_checkpoint(tmp_path):
    solver = StagedSolver.from_checkpoints(
        edges=tiny_checkpoint(tmp_path, 4, stage="edges"), device="cpu"
    )
    assert_solves(solver, play("Rw U"))


def test_edges_checkpoint_must_be_stage2(tmp_path):
    with pytest.raises(ValueError, match="edges"):
        StagedSolver.from_checkpoints(edges=tiny_checkpoint(tmp_path, 4, stage="centers"), device="cpu")


# --- edge sub-stages and beam search -------------------------------------------------

def tiny_edges_checkpoint(tmp_path, target):
    trainer = DaviTrainer(DaviConfig(
        n=4, stage="edges", edges_target=target, device="cpu", batch_size=8, hidden1=16, hidden2=8,
        num_blocks=1, eval_interval=0, eval_per_depth=1, checkpoint_interval=0,
        run_dir=str(tmp_path / f"edges{target}"),
    ))
    return trainer.save_checkpoint()


def test_split_edges_run_each_sub_stage_in_order():
    solver = StagedSolver("cpu", settings=SearchSettings(time_limit=30), edge_targets=(4, 8, 12))
    result = assert_solves(solver, play("Rw U Fw"))
    assert [s.name for s in result.stages] == ["centers", "edges4", "edges8", "edges12", "parity", "finish"]


def test_edge_targets_must_rise_and_end_at_twelve():
    for bad in [(4, 8), (8, 4, 12), (0, 12), (4, 4, 12)]:
        with pytest.raises(ValueError, match="edge targets"):
            StagedSolver("cpu", edge_targets=bad)


def test_one_edges_heuristic_per_sub_stage():
    with pytest.raises(ValueError, match="edges heuristics"):
        StagedSolver("cpu", edges=[None, None], edge_targets=(4, 8, 12))


def test_sub_stage_checkpoints_must_match_their_targets(tmp_path):
    four, twelve = tiny_edges_checkpoint(tmp_path, 4), tiny_edges_checkpoint(tmp_path, None)
    solver = StagedSolver.from_checkpoints(edges=[four, "none", twelve], edge_targets=(4, 8, 12),
                                           device="cpu")
    assert solver.edge_stages == ["edges4", "edges8", "edges12"]
    with pytest.raises(ValueError, match="trained to pair 12"):
        StagedSolver.from_checkpoints(edges=[twelve, "none", twelve], edge_targets=(4, 8, 12),
                                      device="cpu")


def test_beam_search_can_run_the_edges_sub_stages():
    beam = SearchSettings(method="beam", beam_width=2000, beam_steps=20, time_limit=30)
    solver = StagedSolver("cpu", settings=SearchSettings(time_limit=30), edges_settings=beam,
                          edge_targets=(6, 12))
    assert_solves(solver, play("Rw U Fw R"))


def test_beam_search_can_run_every_stage():
    beam = SearchSettings(method="beam", beam_width=2000, beam_steps=20, time_limit=30)
    assert_solves(StagedSolver("cpu", settings=beam), play("Rw U F"))


def test_unknown_search_method_is_rejected():
    with pytest.raises(ValueError, match="method"):
        SearchSettings(method="dfs")


def test_finish_stage_can_use_its_own_search():
    beam = SearchSettings(method="beam", beam_width=2000, beam_steps=20, time_limit=30)
    solver = StagedSolver("cpu", settings=SearchSettings(time_limit=30), finish_settings=beam)
    assert solver.finish_settings is beam and solver.edges_settings is solver.settings
    assert_solves(solver, play("Rw U"))


def test_orient_3x3_maps_moves_back_to_the_original_orientation():
    from cube_rl.staged import orient_3x3
    from cube_rl.moves import apply_sequence, move_table
    from cube_rl.coords import solved_state
    table3 = move_table(3)
    for rotation in stages.whole_cube_rotations(3):
        scrambled = apply_sequence(solved_state(3), "R U F' L2 D B'".split(), table3)
        state = scrambled[rotation]                  # the same cube, held another way
        oriented, to_original = orient_3x3(state)
        assert np.array_equal(oriented, scrambled)
        # a solution found on the oriented cube, mapped back, solves the original
        found = "B D' L2 F U' R'".split()
        assert np.array_equal(apply_sequence(oriented, found, table3), solved_state(3))
        mapped = apply_sequence(state, [to_original[t] for t in found], table3)
        faces = mapped.reshape(6, 9)
        assert (faces == faces[:, :1]).all()


def test_finish_runs_on_a_rotated_reduced_cube():
    # Uw Dw' turns the whole 4x4, so its centers no longer read U..B = 0..5.
    from cube_rl.moves import apply_sequence, move_table
    from cube_rl.coords import solved_state
    state = apply_sequence(solved_state(4), "Uw Dw' R U".split(), move_table(4))
    solver = StagedSolver(device="cpu")
    result = solver.solve(state)
    assert result.solved
    assert [s.name for s in result.stages] == ["centers", "edges", "parity", "finish"]

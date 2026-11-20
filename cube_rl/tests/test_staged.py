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

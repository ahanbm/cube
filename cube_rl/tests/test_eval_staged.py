import numpy as np

from cube_rl.coords import solved_state
from cube_rl.eval_staged import run, summarise
from cube_rl.moves import apply_sequence, move_table
from cube_rl.staged import StagedSolver


def test_summary_counts_solved_cubes_and_stages():
    table = move_table(4)
    states = np.stack([apply_sequence(solved_state(4), seq, table) for seq in (["R"], ["Uw", "F"])])
    records = run(StagedSolver(), states, echo=lambda *_: None)
    summary = summarise(records)
    assert summary["solved"] == 2 and summary["failed_at"] == {}
    assert summary["per_stage"]["finish"]["reached"] == 2
    assert all(r["solution"] for r in records)

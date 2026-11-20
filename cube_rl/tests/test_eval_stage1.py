import pytest

from cube_rl.davi import DaviConfig, DaviTrainer
from cube_rl.eval_stage1 import VALUE_DEPTHS, evaluate, load
from cube_rl.staged import SearchSettings


@pytest.fixture
def checkpoint(tmp_path):
    config = DaviConfig(n=4, stage="centers", device="cpu", hidden1=32, hidden2=16, num_blocks=1,
                        batch_size=8, max_scramble=3, eval_per_depth=2, run_dir=str(tmp_path))
    return DaviTrainer(config).save_checkpoint()


def test_rejects_full_cube_checkpoints(tmp_path):
    config = DaviConfig(n=2, device="cpu", hidden1=8, hidden2=8, num_blocks=1, eval_per_depth=1,
                        run_dir=str(tmp_path))
    with pytest.raises(ValueError, match="stage-1"):
        load(DaviTrainer(config).save_checkpoint())


def test_evaluate_reports_every_section(checkpoint):
    out = evaluate(checkpoint, count=2, depth=3, settings=SearchSettings(time_limit=5.0),
                   baseline=True, echo=lambda *_: None)
    assert out["iteration"] == 0
    assert list(out["value_by_depth"]) == list(VALUE_DEPTHS)
    assert out["greedy"]["cubes"] == 2
    for name in ("bwas", "baseline"):
        assert out[name]["summary"]["cubes"] == 2
        assert len(out[name]["records"]) == 2
    # The hand heuristic solves 3-move scrambles, so the search plumbing works.
    assert out["baseline"]["summary"]["solved"] == 2

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cube_rl.bfs import canonicalize, exact_table  # noqa: E402
from cube_rl.davi import DaviConfig, DaviTrainer  # noqa: E402
from cube_rl.supervised import sample_batch, train_supervised  # noqa: E402


def test_batch_labels_are_the_exact_distance_of_each_rotated_state():
    table = exact_table("htm")
    states, dists = sample_batch(table, 500, np.random.default_rng(0))
    assert np.array_equal(table.distance(states), dists.astype(np.uint8))


def test_batches_include_rotated_states():
    """Labels must hold in every orientation, as the DAVI networks see them."""
    states, _ = sample_batch(exact_table("htm"), 500, np.random.default_rng(1))
    assert not np.array_equal(canonicalize(states), states)


def test_short_supervised_run_produces_a_loadable_checkpoint(tmp_path):
    config = DaviConfig(
        n=2, device="cpu", batch_size=64, iterations=4, hidden1=32, hidden2=16,
        num_blocks=1, eval_interval=0, eval_per_depth=1, checkpoint_interval=0,
        run_dir=str(tmp_path / "run"),
    )
    trainer = DaviTrainer(config)
    log = train_supervised(trainer, 4, log_interval=2, echo=lambda *_: None)
    path = trainer.save_checkpoint()

    assert [r["iteration"] for r in log] == [2, 4]
    assert all(np.isfinite(r["loss"]) for r in log)
    resumed = DaviTrainer.from_checkpoint(path)
    assert resumed.iteration == 4
    for a, b in zip(resumed.net.state_dict().values(), resumed.target_net.state_dict().values()):
        assert torch.equal(a, b)

import pytest

torch = pytest.importorskip("torch")

from cube_rl.davi import DaviConfig, DaviTrainer  # noqa: E402
from cube_rl.exact_eval import evaluate_against_table, format_report  # noqa: E402


def tiny_trainer(tmp_path, n=2):
    return DaviTrainer(DaviConfig(
        n=n, device="cpu", batch_size=64, max_scramble=4, hidden1=32, hidden2=16,
        num_blocks=1, iterations=2, eval_interval=0, eval_per_depth=4,
        checkpoint_interval=0, run_dir=str(tmp_path / "run"),
    ))


def test_report_covers_every_distance_with_consistent_metrics(tmp_path):
    report = evaluate_against_table(tiny_trainer(tmp_path), per_distance=3, uniform=50, max_steps=5)

    rows = report["by_distance"]
    assert [r["distance"] for r in rows] == list(range(1, 12))
    for r in rows:
        assert 0.0 <= r["greedy_optimal"] <= r["greedy_solved"] <= 1.0
        assert r["mae"] >= abs(r["bias"]) - 1e-9
    # Greedy always takes a solved successor when one exists, whatever the network.
    assert rows[0]["greedy_solved"] == rows[0]["greedy_optimal"] == 1.0

    uniform = report["uniform_random"]
    assert uniform["count"] == 50
    assert 0.0 <= uniform["greedy_optimal"] <= uniform["greedy_solved"] <= 1.0
    assert "uniform random 2x2" in format_report("tiny", report)


def test_rejects_cubes_without_an_exact_table(tmp_path):
    with pytest.raises(ValueError, match="2x2"):
        evaluate_against_table(tiny_trainer(tmp_path, n=3))

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cube_rl.bfs import exact_table  # noqa: E402
from cube_rl.engine import CubeEngine  # noqa: E402
from cube_rl.heuristics import (  # noqa: E402
    compare_to_exact,
    exact_heuristic,
    misplaced_divisor,
    misplaced_heuristic,
    noisy_heuristic,
)
from cube_rl.pruning import rotation_perms  # noqa: E402
from cube_rl.search import bwas, zero_heuristic  # noqa: E402


def as_torch(states, distances):
    return torch.as_tensor(states), torch.as_tensor(distances.astype(np.int64))


@pytest.fixture(scope="module")
def table():
    return exact_table("htm")


@pytest.fixture(scope="module")
def engine():
    return CubeEngine(2, device="cpu")


@pytest.fixture(scope="module")
def sample(table):
    return as_torch(*table.sample_uniform(10_000, np.random.default_rng(0)))


# --- misplaced -------------------------------------------------------------------


def test_misplaced_divisor():
    # a quarter or half turn carries 2 stickers onto each of 4 side faces on a
    # 2x2, 3 on a 3x3; a 4x4 wide turn carries 2 layers of 4
    assert [misplaced_divisor(CubeEngine(n, device="cpu")) for n in (2, 3, 4)] == [8, 12, 32]


def test_misplaced_never_overestimates(table, engine, sample):
    states, distances = sample
    h = misplaced_heuristic(engine)(states)
    assert (h <= distances.float() + 1e-6).all()


def test_misplaced_drops_by_at_most_one_per_move(engine, sample):
    # the stronger property behind it: consistency, h(s) <= 1 + h(child)
    h = misplaced_heuristic(engine)
    states = sample[0][:500]
    children = engine.expand(states).reshape(-1, 24)
    assert (h(states).repeat_interleave(18) <= h(children) + 1 + 1e-6).all()


def test_misplaced_is_zero_exactly_when_solved(engine, sample):
    h = misplaced_heuristic(engine)
    rotated = engine.solved(1)[0][torch.tensor(rotation_perms(2), dtype=torch.long)]
    assert (h(rotated) == 0).all()
    states, distances = sample
    assert (h(states[distances > 0]) > 0).all()


def test_misplaced_only_tells_distances_apart_near_solved(engine, table):
    # One turn misplaces exactly 8 stickers (h = 1). After about three turns
    # every face is mixed and the estimate levels off near 1.7 whatever the true
    # distance, so on uniformly random states it carries almost no signal.
    h = misplaced_heuristic(engine)
    states, distances = as_torch(*table.sample(300, np.random.default_rng(5)))
    means = [h(engine.solved(1)).item()]
    means += [h(states[distances == d]).mean().item() for d in range(1, 12)]
    assert means[0] == 0 and means[1] == 1
    assert means[0] < means[1] < means[2] < means[3]
    assert max(means[4:]) - min(means[4:]) < 0.3


# --- exact and noisy -------------------------------------------------------------


def test_search_with_exact_distances(engine, table):
    h = exact_heuristic(table)
    states, distances = as_torch(*table.sample_uniform(20, np.random.default_rng(1)))
    for state, d in zip(states, distances.tolist()):
        # Every node on a shortest path ties on f = g + h. Ties go to the node
        # added first, so A* also expands the other equally short branches.
        a_star = bwas(engine, state, h, weight=1.0)
        assert a_star.solved and a_star.length == d
        assert d <= a_star.nodes_expanded < 20 * d
        # Just below weight 1, deeper nodes win ties: one expansion per move.
        straight = bwas(engine, state, h, weight=0.99)
        assert straight.length == d and straight.nodes_expanded == d


def test_noise_zero_is_the_base(table, sample):
    states = sample[0][:1000]
    exact = exact_heuristic(table)
    assert torch.equal(noisy_heuristic(exact, 0.0)(states), exact(states))


def test_noise_is_fixed_per_state(table, sample):
    states = sample[0][:1000]
    h = noisy_heuristic(exact_heuristic(table), 1.0, seed=3)
    first = h(states)
    assert torch.equal(h(states), first), "same state, same value, every call"
    assert torch.equal(h(states[100:200]), first[100:200]), "independent of batch"
    other = noisy_heuristic(exact_heuristic(table), 1.0, seed=4)(states)
    assert not torch.equal(other, first), "the seed changes the noise"


def test_noise_has_the_requested_spread(sample):
    states = sample[0]
    h = noisy_heuristic(lambda s: torch.full((s.shape[0],), 100.0), 2.0)
    noise = h(states) - 100.0
    assert abs(noise.mean().item()) < 0.1
    assert abs(noise.std().item() - 2.0) < 0.1


def test_noise_clamps_at_zero(sample):
    h = noisy_heuristic(zero_heuristic, 1.0)
    assert (h(sample[0][:1000]) >= 0).all()


# --- compare_to_exact ------------------------------------------------------------


def test_compare_to_exact_on_perfect_and_constant(table, sample):
    perfect = compare_to_exact(exact_heuristic(table), *sample)
    assert perfect["mean_abs_error"] == 0 and perfect["overestimate_fraction"] == 0
    assert perfect["correlation"] == pytest.approx(1.0)
    assert all(row["mean_error"] == 0 for row in perfect["by_distance"])

    states, distances = sample
    five = compare_to_exact(lambda s: torch.full((s.shape[0],), 5.0), states, distances)
    rows = {row["distance"]: row for row in five["by_distance"]}
    assert rows[3]["mean_error"] == 2.0 and rows[3]["overestimate_fraction"] == 1.0
    assert rows[9]["mean_error"] == -4.0 and rows[9]["overestimate_fraction"] == 0.0
    assert sum(row["count"] for row in five["by_distance"]) == len(distances)

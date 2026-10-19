import pytest

torch = pytest.importorskip("torch")

from cube_rl.engine import CubeEngine  # noqa: E402
from cube_rl.exact2x2 import EXPECTED_COUNTS, NUM_STATES, Exact2x2, pack, unpack  # noqa: E402
from cube_rl.pruning import rotation_perms  # noqa: E402
from cube_rl.tests.test_search import bfs_distance  # noqa: E402


@pytest.fixture(scope="module")
def table():
    return Exact2x2.load()


@pytest.fixture(scope="module")
def engine():
    return CubeEngine(2, device="cpu")


def test_table_matches_known_2x2_distribution(table):
    # The published 2x2 distribution, half-turn metric, up to rotation. A wrong
    # move table, pack or BFS shifts these counts, so this checks all three.
    assert len(table) == NUM_STATES == 3_674_160
    assert table.counts() == list(EXPECTED_COUNTS)
    assert max(table.distances) == 11


def test_keys_are_sorted_and_unique(table):
    assert (table.keys[1:] > table.keys[:-1]).all()


def test_pack_round_trips(engine, table):
    states, _ = table.sample(500, torch.Generator().manual_seed(0))
    assert torch.equal(unpack(pack(states)), states)


def test_every_orientation_of_solved_is_distance_0(engine, table):
    rotated = engine.solved(1)[0][torch.tensor(rotation_perms(2), dtype=torch.long)]
    assert table.distance(rotated).tolist() == [0] * 24


def test_distance_agrees_with_independent_bfs(engine, table):
    # random full-move-set scrambles, in whatever orientation they end up in
    generator = torch.Generator().manual_seed(1)
    states, _ = engine.random_scrambles(60, 5, min_depth=1, generator=generator)
    expected = [bfs_distance(engine, s, limit=5) for s in states]
    assert table.distance(states).tolist() == expected


def test_distance_is_the_same_in_every_orientation(table):
    states, distances = table.sample(50, torch.Generator().manual_seed(2))
    for perm in torch.tensor(rotation_perms(2), dtype=torch.long):
        assert torch.equal(table.distance(states[:, perm]), distances)


def test_neighbours_differ_by_at_most_one_and_one_is_closer(engine, table):
    # Exact distance obeys the triangle inequality across one move, and every
    # unsolved state has at least one move that brings it one closer.
    states, distances = table.sample(300, torch.Generator().manual_seed(3))
    children = engine.expand(states)  # (B, 18, 24)
    child_d = table.distance(children.reshape(-1, 24)).view(len(states), -1)
    assert ((child_d - distances[:, None]).abs() <= 1).all()
    unsolved = distances > 0
    assert (child_d[unsolved].min(dim=1).values == distances[unsolved] - 1).all()


def test_sample_at_a_distance(table):
    states, distances = table.sample(40, torch.Generator().manual_seed(4), distance=11)
    assert distances.tolist() == [11] * 40
    assert table.distance(states).tolist() == [11] * 40


def test_illegal_state_is_rejected(engine, table):
    bad = engine.solved(1).clone()
    bad[0, 0], bad[0, 4] = bad[0, 4].item(), bad[0, 0].item()  # swap two stickers
    with pytest.raises(ValueError):
        table.distance(bad)

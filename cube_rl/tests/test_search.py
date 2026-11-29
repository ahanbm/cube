import zlib

import pytest

torch = pytest.importorskip("torch")

from cube_rl.encoding import input_dim, one_hot  # noqa: E402
from cube_rl.engine import CubeEngine  # noqa: E402
from cube_rl.model import CostToGoNet  # noqa: E402
from cube_rl.notation import inverse_sequence  # noqa: E402
from cube_rl.search import (  # noqa: E402
    beam_search,
    bwas,
    net_heuristic,
    verify_path,
    zero_heuristic,
)


class ConstantNet(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = float(value)

    def forward(self, x):
        return torch.full((x.shape[0],), self.value)


class GraphEngine:
    """Stand-in for CubeEngine over a small directed graph, one node id per state.

    The cube has so many equally short routes that some search bugs never change
    an answer there, so the tests that pin down reopening and stale-entry
    handling run on hand-built graphs instead. Missing moves are self-loops,
    which BWAS drops as already-seen states. Its tokens are not cube moves, so
    searches over it pass `prune=False, rotations=False`.
    """

    def __init__(self, num_nodes, edges, goals):
        out = [[] for _ in range(num_nodes)]
        for a, b in edges:
            out[a].append(b)
        self.num_moves = max(len(o) for o in out)
        table = [o + [i] * (self.num_moves - len(o)) for i, o in enumerate(out)]
        self.next = torch.tensor(table, dtype=torch.uint8)
        self.goals = torch.tensor(sorted(goals), dtype=torch.uint8)
        self.tokens = tuple(f"m{i}" for i in range(self.num_moves))
        self.num_stickers = 1
        self.device = torch.device("cpu")

    def expand(self, states):
        return self.next[states[:, 0].long()].unsqueeze(-1)

    def is_goal(self, states):
        return torch.isin(states[..., 0], self.goals)

    def state(self, node):
        return torch.tensor([node], dtype=torch.uint8)


PLAIN = {"prune": False, "rotations": False}


def table_heuristic(values):
    table = torch.tensor(values, dtype=torch.float32)
    return lambda states: table[states[:, 0].long()]


@pytest.fixture(scope="module")
def engine():
    return CubeEngine(2, device="cpu")


def scrambles(engine, count, max_depth, min_depth=1, seed=0):
    generator = torch.Generator().manual_seed(seed)
    states, _ = engine.random_scrambles(count, max_depth, min_depth, generator=generator)
    return states


def bfs_distance(engine, start, limit=6):
    """Shortest distance to the goal by brute-force BFS, independent of search.py."""
    frontier = start.reshape(1, -1)
    seen = {frontier[0].numpy().tobytes()}
    for depth in range(limit + 1):
        if engine.is_goal(frontier).any():
            return depth
        children = engine.expand(frontier).reshape(-1, engine.num_stickers)
        fresh = []
        for row in children:
            key = row.numpy().tobytes()
            if key not in seen:
                seen.add(key)
                fresh.append(row)
        frontier = torch.stack(fresh)
    raise AssertionError(f"no goal within {limit} moves")


def not_goal_half(engine):
    """Admissible and consistent: every unsolved state is at least one move away."""
    return lambda states: (~engine.is_goal(states)).float() * 0.5


@pytest.fixture(scope="module")
def exact_distances(engine):
    """Distance to the goal for every 2x2 state within 4 moves of it.

    Multi-source BFS from all solved orientations. Moves are invertible, so the
    distance from the goal set to a state equals the distance back.
    """
    goals, frontier = {}, engine.solved(1)
    seen = {frontier[0].numpy().tobytes()}
    for _ in range(4):
        children = engine.expand(frontier).reshape(-1, engine.num_stickers)
        fresh = []
        for row in children:
            key = row.numpy().tobytes()
            if key not in seen:
                seen.add(key)
                fresh.append(row)
        frontier = torch.stack(fresh)
        for row in frontier[engine.is_goal(frontier)]:
            goals[row.numpy().tobytes()] = row
    goals[engine.solved(1)[0].numpy().tobytes()] = engine.solved(1)[0]
    assert len(goals) == 24, "a 2x2 has 24 solved orientations"

    distances = dict.fromkeys(goals, 0)
    frontier = torch.stack(list(goals.values()))
    for depth in range(1, 5):
        children = engine.expand(frontier).reshape(-1, engine.num_stickers)
        fresh = []
        for row in children:
            key = row.numpy().tobytes()
            if key not in distances:
                distances[key] = depth
                fresh.append(row)
        frontier = torch.stack(fresh)
    return distances


def inconsistent_heuristic(distances):
    """Admissible but not consistent: exact on half the states, 0 on the rest.

    A* stays optimal under this only if it reopens a state reached again with a
    smaller g, so this is what exercises the reopen and stale-entry code.
    """

    def heuristic(states):
        values = []
        for row in states.cpu():
            key = row.numpy().tobytes()
            values.append(distances.get(key, 0) if zlib.crc32(key) % 2 else 0)
        return torch.tensor(values, dtype=torch.float32)

    return heuristic


# --- Phase 1: interfaces --------------------------------------------------------


def test_zero_heuristic_shape(engine):
    h = zero_heuristic(engine.solved(5))
    assert h.shape == (5,) and not h.any()


def test_net_heuristic_matches_direct_eval(engine):
    torch.manual_seed(0)
    net = CostToGoNet(input_dim(engine.num_stickers), hidden1=32, hidden2=16, num_blocks=1)
    states = scrambles(engine, 40, 6)
    net.eval()
    with torch.no_grad():
        direct = net(one_hot(states)).clamp_min(0)
    net.train()

    assert torch.allclose(net_heuristic(net)(states), direct)
    assert torch.allclose(net_heuristic(net, chunk=7)(states), direct)
    assert net.training, "net_heuristic must restore training mode"


def test_net_heuristic_clamps_and_handles_empty(engine):
    h = net_heuristic(ConstantNet(-3.0))
    assert torch.equal(h(engine.solved(4)), torch.zeros(4))
    assert h(engine.solved(4)[:0]).shape == (0,)


def test_verify_path(engine):
    scramble = "R U F' U2 R'".split()
    start = engine.apply_sequence(engine.solved(1), scramble)[0]
    assert verify_path(engine, start, inverse_sequence(scramble))
    assert not verify_path(engine, start, ["R"])


# --- Phase 2: BWAS --------------------------------------------------------------


@pytest.mark.parametrize("shape", [(1, -1), (-1,)])
def test_solved_start_returns_empty_path(engine, shape):
    result = bwas(engine, engine.solved(1).reshape(*shape))
    assert result.solved and result.path == [] and result.length == 0
    assert result.nodes_expanded == 0


def test_every_single_move_is_solved_in_one(engine):
    for token in engine.tokens:
        start = engine.apply_sequence(engine.solved(1), [token])
        result = bwas(engine, start)
        assert result.solved and result.length == 1
        assert verify_path(engine, start, result.path)


def test_a_star_is_optimal_with_goal_on_pop(engine):
    for start in scrambles(engine, 25, 4, seed=1):
        result = bwas(engine, start, goal_on_generate=False)
        assert result.solved
        assert verify_path(engine, start, result.path)
        assert result.length == bfs_distance(engine, start)


def test_a_star_is_optimal_with_admissible_heuristic(engine):
    h = not_goal_half(engine)
    for start in scrambles(engine, 25, 4, seed=2):
        result = bwas(engine, start, h, goal_on_generate=False)
        assert result.solved and result.length == bfs_distance(engine, start)


def test_a_star_reopens_with_inconsistent_heuristic(engine, exact_distances):
    h = inconsistent_heuristic(exact_distances)
    for start in scrambles(engine, 25, 4, min_depth=3, seed=7):
        result = bwas(engine, start, h, goal_on_generate=False)
        assert result.solved
        assert result.length == exact_distances[start.numpy().tobytes()]


def test_reopens_state_found_by_shorter_path():
    # S=0 A=1 B=2 C=3 X=4 Y=5 G=6. Shortest: S A X Y G (4). The heuristic is
    # admissible but makes A look far (h=3), so X is first reached via S B C X
    # with g=3. Only by reopening X at g=2 once A is expanded does A* return 4.
    graph = GraphEngine(7, [(0, 1), (0, 2), (2, 3), (3, 4), (1, 4), (4, 5), (5, 6)], {6})
    h = table_heuristic([0, 3, 0, 0, 0, 0, 0])
    result = bwas(graph, graph.state(0), h, goal_on_generate=False, **PLAIN)
    assert result.solved and result.length == 4
    # S B C X(g3) A X(g2) Y(g3). The stale Y(g4) left in the heap pops before G
    # and must be skipped, not expanded.
    assert result.nodes_expanded == 7


def test_goal_on_generate_prefers_lowest_g_hit():
    # S=0 A=1 B=2 Z=3 C=4 G=5. h(A)=1 delays A, so A (g1) and C (g2) are popped
    # in the same batch and both generate G. The g1 parent gives the shorter path.
    graph = GraphEngine(6, [(0, 1), (0, 2), (0, 3), (2, 4), (1, 5), (4, 5)], {5})
    h = table_heuristic([0, 1, 0, 0, 0, 0])
    result = bwas(graph, graph.state(0), h, batch_size=2, **PLAIN)
    assert result.solved and result.length == 2


def test_weight_trades_length_for_greed():
    # S=0 A=1 B=2 C=3 D=4 G=5. Short route S A G; h makes the long route S B C D G
    # look better. Greedy (weight 0) follows h alone; A* (weight 1) counts g too.
    graph = GraphEngine(6, [(0, 1), (0, 2), (1, 5), (2, 3), (3, 4), (4, 5)], {5})
    h = table_heuristic([0, 1, 0, 0, 0, 0])
    start = graph.state(0)
    assert bwas(graph, start, h, weight=1.0, goal_on_generate=False, **PLAIN).length == 2
    assert bwas(graph, start, h, weight=0.0, goal_on_generate=False, **PLAIN).length == 4


@pytest.mark.parametrize("batch_size", [1, 7, 64])
def test_batch_size_keeps_uniform_cost_optimal(engine, batch_size):
    # with h=0 nodes pop in g order, so checking goals on generation stays optimal
    for start in scrambles(engine, 15, 4, seed=3):
        result = bwas(engine, start, batch_size=batch_size)
        assert result.solved
        assert verify_path(engine, start, result.path)
        assert result.length == bfs_distance(engine, start)


def test_net_heuristic_drives_bwas(engine):
    # An untrained net carries no signal, so greedy on it is a random walk; this
    # only checks the plumbing, on scrambles short enough for any search.
    torch.manual_seed(0)
    net = CostToGoNet(input_dim(engine.num_stickers), hidden1=32, hidden2=16, num_blocks=1)
    h = net_heuristic(net)
    for weight in (0.0, 0.6):
        for start in scrambles(engine, 10, 2, seed=4):
            result = bwas(engine, start, h, weight=weight, batch_size=16)
            assert result.solved
            assert verify_path(engine, start, result.path)


def test_greedy_follows_an_informative_heuristic(engine, exact_distances):
    # with exact distances greedy walks straight down: shortest path, one
    # expansion per move. States outside the depth-4 table are 5+ moves out.
    h = lambda states: torch.tensor(  # noqa: E731
        [exact_distances.get(row.numpy().tobytes(), 5) for row in states], dtype=torch.float32
    )
    for start in scrambles(engine, 10, 4, min_depth=3, seed=8):
        result = bwas(engine, start, h, weight=0.0)
        assert result.solved
        assert result.length == exact_distances[start.numpy().tobytes()]
        assert result.nodes_expanded == result.length


def test_search_is_deterministic(engine):
    start = scrambles(engine, 1, 5, min_depth=5, seed=5)[0]
    h = not_goal_half(engine)
    first = bwas(engine, start, h, weight=0.6, batch_size=8)
    second = bwas(engine, start, h, weight=0.6, batch_size=8)
    assert first.path == second.path
    assert first.nodes_generated == second.nodes_generated
    assert first.nodes_expanded == second.nodes_expanded


def test_node_limit_stops_unsolved(engine):
    start = engine.apply_sequence(engine.solved(1), "R U F R' U' F'".split())
    result = bwas(engine, start, max_nodes=50)
    assert not result.solved and result.path == [] and result.length is None
    assert result.nodes_generated >= 50


def test_time_limit_stops_unsolved(engine):
    start = engine.apply_sequence(engine.solved(1), "R U".split())
    result = bwas(engine, start, time_limit=0.0)
    assert not result.solved and result.iterations == 0


def test_custom_goal_test(engine):
    def u_face_done(states):
        u = states[:, : engine.n * engine.n]
        return (u == u[:, :1]).all(dim=1)

    start = engine.apply_sequence(engine.solved(1), "R U F' R2".split())
    result = bwas(engine, start, goal=u_face_done)
    assert result.solved
    assert verify_path(engine, start, result.path, goal=u_face_done)
    # one face is easier than the whole cube
    assert result.length < bfs_distance(engine, start)


def test_runs_on_3x3():
    engine = CubeEngine(3, device="cpu")
    for start in scrambles(engine, 5, 2, seed=6):
        result = bwas(engine, start, batch_size=32)
        assert result.solved and result.length == bfs_distance(engine, start)


def test_rejects_empty_batch(engine):
    with pytest.raises(ValueError):
        bwas(engine, engine.solved(1), batch_size=0)


# --- beam search -------------------------------------------------------------------

def test_beam_solved_start_returns_empty_path(engine):
    result = beam_search(engine, engine.solved(1), zero_heuristic)
    assert result.solved and result.path == [] and result.nodes_expanded == 0


def test_beam_solves_every_single_move_in_one(engine):
    for token in engine.tokens:
        start = engine.apply_sequence(engine.solved(1), [token])
        result = beam_search(engine, start, zero_heuristic, width=4)
        assert result.solved and result.length == 1
        assert verify_path(engine, start, result.path)


def test_wide_beam_is_breadth_first_and_optimal(engine):
    # Wider than any layer within 4 moves of solved, so nothing is cut and the
    # first goal found is at the shortest depth.
    for start in scrambles(engine, 10, 4, seed=11):
        result = beam_search(engine, start, zero_heuristic, width=10**6)
        assert result.solved and result.length == bfs_distance(engine, start)
        assert verify_path(engine, start, result.path)


def test_narrow_beam_follows_an_informative_heuristic(engine, exact_distances):
    def exact(states):
        return torch.tensor([float(exact_distances.get(s.numpy().tobytes(), 5)) for s in states])

    for start in scrambles(engine, 10, 4, min_depth=4, seed=12):
        result = beam_search(engine, start, exact, width=1, max_steps=10)
        assert result.solved and verify_path(engine, start, result.path)


def test_beam_stops_unsolved_after_max_steps(engine):
    start = engine.apply_sequence(engine.solved(1), "R U F' R2 U'".split())
    result = beam_search(engine, start, zero_heuristic, width=2, max_steps=1)
    assert not result.solved and result.path == [] and result.iterations == 1


def test_beam_time_limit_stops_unsolved(engine):
    start = engine.apply_sequence(engine.solved(1), "R U F' R2 U'".split())
    result = beam_search(engine, start, zero_heuristic, width=2, time_limit=0.0)
    assert not result.solved


def test_beam_custom_goal_and_small_heuristic_chunks(engine):
    def u_face_done(states):
        u = states[:, : engine.n * engine.n]
        return (u == u[:, :1]).all(dim=1)

    start = engine.apply_sequence(engine.solved(1), "R U F' R2".split())
    result = beam_search(engine, start, zero_heuristic, goal=u_face_done, width=1000, chunk=7)
    assert result.solved
    assert verify_path(engine, start, result.path, goal=u_face_done)


def test_beam_runs_on_3x3_with_pruning():
    engine = CubeEngine(3, device="cpu")
    for start in scrambles(engine, 3, 3, seed=13):
        result = beam_search(engine, start, zero_heuristic, width=10**6)
        assert result.solved and result.length == bfs_distance(engine, start)


def test_beam_rejects_zero_width(engine):
    with pytest.raises(ValueError):
        beam_search(engine, engine.solved(1), zero_heuristic, width=0)


def test_chunked_state_hashes_match_one_pass(engine):
    from cube_rl.search import _state_hashes

    states = scrambles(engine, 50, 5, seed=14)
    weights = torch.randint(-(2**62), 2**62, (engine.num_stickers,), dtype=torch.long)
    assert torch.equal(_state_hashes(states, weights, chunk=7), _state_hashes(states, weights))

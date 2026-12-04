"""Heuristic search over cube states: Batch Weighted A* (BWAS) from DeepCubeA.

A cost-to-go net only scores states; search turns those scores into a move
sequence. Nothing here imports DAVI. A search takes a `Heuristic` and a `GoalTest`
as plain callables, so the same code runs on the 2x2, the 3x3 and each 4x4 stage,
and a hand-written heuristic or an exact distance table drops in for the net.

BWAS scores nodes with `f = weight * g + h` and expands the `batch_size` lowest-f
nodes per iteration, so the heuristic sees one large batch per iteration instead
of one state at a time. Two settings reduce it to textbook algorithms:

    weight=1, batch_size=1  -> A*
    weight=0                -> greedy best-first

States live on the CPU between iterations and move to the engine's device once
per iteration, for `expand`, the goal test and the heuristic.
"""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass
from typing import Callable

import torch

from .encoding import one_hot
from .engine import CubeEngine
from .pruning import canonical, closed_under_rotation, commuting_prune_mask, rotation_perms

Heuristic = Callable[[torch.Tensor], torch.Tensor]  # (B, S) uint8 -> (B,) float
GoalTest = Callable[[torch.Tensor], torch.Tensor]   # (B, S) uint8 -> (B,) bool


@dataclass
class SearchResult:
    solved: bool
    path: list[str]          # move tokens; empty when unsolved or already solved
    nodes_generated: int     # nodes stored, start included
    nodes_expanded: int      # nodes whose successors were generated
    iterations: int
    seconds: float
    successors_considered: int = 0  # successors goal-tested and looked up after pruning

    @property
    def length(self) -> int | None:
        return len(self.path) if self.solved else None


def zero_heuristic(states: torch.Tensor) -> torch.Tensor:
    """h = 0. With weight=1 this makes BWAS uniform-cost search."""
    return torch.zeros(states.shape[0], device=states.device)


def net_heuristic(net: torch.nn.Module, chunk: int = 0, view=None) -> Heuristic:
    """Wrap a cost-to-go net as a Heuristic.

    Runs in eval mode under no_grad, restoring the net's previous mode afterwards,
    since BatchNorm in training mode would make h depend on the rest of the batch.
    `chunk` caps rows per forward pass (0 = no cap). `view`, if given, projects
    full states before one-hot encoding (e.g. `stages.center_view` for stage 1).
    Outputs are clamped at zero, matching the clamp on DAVI's training targets.
    """

    def heuristic(states: torch.Tensor) -> torch.Tensor:
        if states.shape[0] == 0:
            return torch.zeros(0, device=states.device)
        param = next(net.parameters(), None)
        device = param.device if param is not None else states.device
        x = states.to(device)
        if view is not None:
            x = view(x)
        was_training = net.training
        net.eval()
        try:
            with torch.no_grad():
                if chunk <= 0 or x.shape[0] <= chunk:
                    out = net(one_hot(x))
                else:
                    out = torch.cat(
                        [net(one_hot(x[i:i + chunk])) for i in range(0, x.shape[0], chunk)]
                    )
        finally:
            net.train(was_training)
        return out.clamp_min(0).to(states.device)

    return heuristic


def verify_path(
    engine: CubeEngine, start: torch.Tensor, path, goal: GoalTest | None = None
) -> bool:
    """True when applying `path` to `start` reaches the goal."""
    goal = goal or engine.is_goal
    state = start.reshape(1, -1).to(engine.device)
    return bool(goal(engine.apply_sequence(state, path))[0])


class _NodeStore:
    """Append-only node arrays. States are a growable CPU uint8 buffer."""

    def __init__(self, num_stickers: int, capacity: int = 1024):
        self.states = torch.empty((capacity, num_stickers), dtype=torch.uint8)
        self.g: list[int] = []
        self.parent: list[int] = []
        self.move: list[int] = []

    def __len__(self) -> int:
        return len(self.g)

    def add(self, states: torch.Tensor, g, parent, move) -> range:
        first = len(self.g)
        needed = first + states.shape[0]
        if needed > self.states.shape[0]:
            capacity = max(needed, 2 * self.states.shape[0])
            grown = torch.empty((capacity, self.states.shape[1]), dtype=torch.uint8)
            grown[:first] = self.states[:first]
            self.states = grown
        self.states[first:needed] = states
        self.g.extend(g)
        self.parent.extend(parent)
        self.move.extend(move)
        return range(first, needed)

    def path_to(self, node: int, tokens) -> list[str]:
        moves = []
        while self.parent[node] >= 0:
            moves.append(tokens[self.move[node]])
            node = self.parent[node]
        return moves[::-1]


def bwas(
    engine: CubeEngine,
    start: torch.Tensor,
    heuristic: Heuristic = zero_heuristic,
    *,
    goal: GoalTest | None = None,
    weight: float = 1.0,
    batch_size: int = 1,
    max_nodes: int = 1_000_000,
    time_limit: float | None = None,
    goal_on_generate: bool = True,
    prune: bool = True,
    rotations: bool | None = None,
) -> SearchResult:
    """Batch Weighted A* from `start`, a single (S,) or (1, S) state.

    `goal_on_generate` checks the goal as children are generated, as DeepCubeA
    does: faster, but the returned path is no longer guaranteed shortest. Set it
    False to check when nodes are popped, which with weight=1, batch_size=1 and an
    admissible heuristic gives A*'s optimality guarantee.

    The search stops unsolved once `max_nodes` are stored or `time_limit` seconds
    have passed, checked at the start of each iteration.

    `prune` skips successors that only reorder or merge commuting same-axis turns.
    `rotations` treats a state and its whole-cube rotations as one state for
    duplicate detection. Its default turns it on exactly when that is safe: the
    default goal test (any orientation counts as solved) and a move set that
    rotations map to itself. Neither option changes the shortest solution length;
    both need `engine.tokens` in cube notation and `engine.n`. See pruning.py.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    if rotations is None:
        rotations = goal is None and closed_under_rotation(engine.n, tuple(engine.tokens))
    elif rotations and not closed_under_rotation(engine.n, tuple(engine.tokens)):
        raise ValueError("rotations=True needs a move set that rotations map to itself")
    goal = goal or engine.is_goal
    clock = time.perf_counter()

    mask = commuting_prune_mask(engine.tokens) if prune else None
    rotation_index = (
        torch.tensor(rotation_perms(engine.n), dtype=torch.long, device=engine.device)
        if rotations else None
    )

    def keys_of(states: torch.Tensor) -> list[bytes]:
        if rotation_index is not None:
            states = canonical(states, rotation_index)
        return [row.tobytes() for row in states.cpu().numpy()]

    start = start.reshape(1, -1).to(engine.device)
    store = _NodeStore(engine.num_stickers)
    store.add(start.cpu(), [0], [-1], [-1])
    expanded = iterations = considered = 0

    def result(solved: bool, node: int | None = None) -> SearchResult:
        path = store.path_to(node, engine.tokens) if node is not None else []
        return SearchResult(
            solved, path, len(store), expanded, iterations, time.perf_counter() - clock,
            considered,
        )

    if bool(goal(start)[0]):
        return result(True, 0)

    # best g seen per state; a heap entry whose g is worse than this is stale
    keys = keys_of(start)
    best_g = {keys[0]: 0}
    tiebreak = itertools.count()
    frontier = [(0.0, next(tiebreak), 0)]

    while frontier:
        if len(store) >= max_nodes:
            break
        if time_limit is not None and time.perf_counter() - clock >= time_limit:
            break
        iterations += 1

        popped = []
        while frontier and len(popped) < batch_size:
            _, _, node = heapq.heappop(frontier)
            if store.g[node] <= best_g[keys[node]]:
                popped.append(node)
        if not popped:
            break

        parents = store.states[popped].to(engine.device)
        if not goal_on_generate:
            hit = goal(parents).nonzero()
            if hit.numel():
                # popped is in f order, so the first hit has the lowest f
                return result(True, popped[int(hit[0])])

        children = engine.expand(parents)  # (B, M, S)
        b, m, s = children.shape
        expanded += b
        parent_g = [store.g[node] for node in popped]

        # j indexes the flattened (parent, move) grid; candidates are the j kept
        # after pruning, and kids holds just those states
        if mask is not None:
            last = torch.tensor([store.move[node] for node in popped])  # -1 = start row
            candidates = mask[last].reshape(-1).nonzero().flatten().tolist()
        else:
            candidates = list(range(b * m))
        considered += len(candidates)
        flat = children.reshape(b * m, s)
        kids = flat[torch.tensor(candidates, dtype=torch.long, device=flat.device)]

        if goal_on_generate:
            hit = goal(kids).nonzero().flatten().tolist()
            if hit:
                j = min((candidates[i] for i in hit), key=lambda j: parent_g[j // m])
                node = store.add(
                    flat[j:j + 1].cpu(), [parent_g[j // m] + 1], [popped[j // m]], [j % m]
                )[0]
                return result(True, node)

        kid_keys = keys_of(kids)
        keep, keep_keys = [], []
        for i, (j, key) in enumerate(zip(candidates, kid_keys)):
            g = parent_g[j // m] + 1
            seen = best_g.get(key)
            if seen is not None and seen <= g:
                continue
            best_g[key] = g
            keep.append(i)
            keep_keys.append(key)
        if not keep:
            continue

        index = torch.tensor(keep, dtype=torch.long)
        h = heuristic(kids[index.to(kids.device)]).float().cpu().tolist()
        kept_j = [candidates[i] for i in keep]
        g_new = [parent_g[j // m] + 1 for j in kept_j]
        nodes = store.add(
            kids.cpu()[index], g_new, [popped[j // m] for j in kept_j], [j % m for j in kept_j]
        )
        keys.extend(keep_keys)
        for node, g, h_value in zip(nodes, g_new, h):
            heapq.heappush(frontier, (weight * g + h_value, next(tiebreak), node))

    return result(False)


# --- beam search -------------------------------------------------------------------

def _state_hashes(states: torch.Tensor, weights: torch.Tensor, chunk: int = 1 << 20) -> torch.Tensor:
    """64-bit hash of each (B, S) uint8 row: a random linear map with int64 wraparound.
    Two different states collide with probability about 2^-64 per pair. Rows are
    hashed `chunk` at a time, since widening to int64 takes 8x the states' memory."""
    if states.shape[0] <= chunk:
        return (states.long() * weights).sum(dim=1)
    return torch.cat([(states[i:i + chunk].long() * weights).sum(dim=1)
                      for i in range(0, states.shape[0], chunk)])


def beam_search(
    engine: CubeEngine,
    start: torch.Tensor,
    heuristic: Heuristic,
    *,
    goal: GoalTest | None = None,
    width: int = 100_000,
    max_steps: int = 100,
    time_limit: float | None = None,
    prune: bool = True,
    chunk: int = 262_144,
) -> SearchResult:
    """Beam search from `start`, a single (S,) or (1, S) state, on the engine's device.

    Each step expands every state in the beam by every move, drops duplicates and
    states already visited, and keeps the `width` children the heuristic ranks
    lowest. g plays no part, so the search keeps moving forward even where the
    heuristic is flat; a wide beam keeps enough alternatives that a noisy estimate
    rarely loses every good line. The goal is tested as children are generated, so
    the returned path has as many moves as steps taken, but it is not guaranteed
    shortest. This is the search CayleyPy uses for the whole 4x4.

    The search stops unsolved after `max_steps` steps, after `time_limit` seconds
    (checked at the start of each step), or if no unvisited child remains.
    `chunk` caps states per heuristic call, which bounds GPU memory.
    """
    if width < 1:
        raise ValueError(f"width must be at least 1, got {width}")
    goal = goal or engine.is_goal
    clock = time.perf_counter()
    device = engine.device
    m = engine.num_moves

    generator = torch.Generator().manual_seed(0x5EED)
    weights = torch.randint(-(2**62), 2**62, (engine.num_stickers,), generator=generator,
                            dtype=torch.long).to(device)
    mask = commuting_prune_mask(engine.tokens).to(device) if prune else None

    beam = start.reshape(1, -1).to(device)
    last_move = torch.full((1,), -1, dtype=torch.long, device=device)
    parents: list[torch.Tensor] = []   # parents[k][i]: index in beam k of beam k+1's row i
    moves: list[torch.Tensor] = []     # moves[k][i]: move that produced beam k+1's row i
    visited = _state_hashes(beam, weights)  # sorted
    generated, expanded = 1, 0

    def path_to(row: int, step: int, final_move: int | None = None) -> list[str]:
        """Moves from the start to row `row` of beam `step`, then `final_move`."""
        ids = [] if final_move is None else [final_move]
        for k in range(step - 1, -1, -1):
            ids.append(int(moves[k][row]))
            row = int(parents[k][row])
        return [engine.tokens[i] for i in reversed(ids)]

    def result(solved: bool, path: list[str], steps: int) -> SearchResult:
        return SearchResult(solved, path, generated, expanded, steps, time.perf_counter() - clock)

    if bool(goal(beam)[0]):
        return result(True, [], 0)

    for step in range(max_steps):
        if time_limit is not None and time.perf_counter() - clock >= time_limit:
            return result(False, [], step)

        children = engine.expand(beam)                    # (B, M, S)
        b = children.shape[0]
        expanded += b
        allowed = mask[last_move] if mask is not None else torch.ones((b, m), dtype=torch.bool,
                                                                       device=device)
        flat_index = allowed.reshape(-1).nonzero().flatten()   # j = parent * M + move
        kids = children.reshape(b * m, -1)[flat_index]

        hit = goal(kids).nonzero().flatten()
        if hit.numel():
            j = int(flat_index[hit[0]])
            return result(True, path_to(j // m, step, j % m), step + 1)

        # Unique, unvisited children, keeping the first copy of each.
        hashes = _state_hashes(kids, weights)
        unique, inverse = torch.unique(hashes, return_inverse=True)
        first = torch.full((unique.numel(),), kids.shape[0], dtype=torch.long, device=device)
        first.scatter_reduce_(0, inverse, torch.arange(kids.shape[0], device=device), reduce="amin")
        fresh = ~torch.isin(unique, visited, assume_unique=True)
        first, unique = first[fresh], unique[fresh]
        if first.numel() == 0:
            return result(False, [], step + 1)
        generated += first.numel()

        candidates = kids[first]
        scores = torch.cat([heuristic(candidates[i:i + chunk]).float().to(device)
                            for i in range(0, candidates.shape[0], chunk)])
        # A stable sort breaks ties by generation order, the same on every device;
        # topk's tie order is platform-dependent, which changed results between machines.
        keep = torch.sort(scores, stable=True).indices[:width]

        j = flat_index[first[keep]]
        parents.append(j // m)
        moves.append(j % m)
        last_move = j % m
        beam = candidates[keep]
        visited = torch.sort(torch.cat([visited, unique[keep]])).values

    return result(False, [], max_steps)

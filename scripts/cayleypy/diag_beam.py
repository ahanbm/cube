"""Instrumented CayleyPy beam search: log per-step diagnostics for one scramble.

Run from third_party/cayleypy-cube with its venv:
  python ../../scripts/cayleypy/diag_beam.py --dataset <alias> --idx 4 --B 1048576
Per step it prints the beam's predicted-distance range, how much of the beam is
carried over from earlier steps, whether the target was generated as a neighbour
(and its rank by predicted value), exact-vs-hash uniqueness, and fp16 ties at the
cutoff.
"""
import argparse, json, time
import torch
from collections import deque
from pilgrim import Pilgrim, Searcher
from pilgrim.utils import state2hash

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--idx", type=int, required=True)
p.add_argument("--B", type=int, default=2**20)
p.add_argument("--num_steps", type=int, default=150)
p.add_argument("--model_id", type=int, default=444)
p.add_argument("--epoch", type=int, default=8192)
p.add_argument("--fp32", action="store_true", help="run the model in float32")
a = p.parse_args()

dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
info = json.load(open(f"logs/model_p002-t000_{a.model_id}.json"))
g = json.load(open("generators/p002.json"))
moves = torch.tensor(g["moves"] if "moves" in g else list(g.values())[0], dtype=torch.int64, device=dev)
V0 = torch.load("targets/p002-t000.pt", weights_only=True, map_location=dev)
model = Pilgrim(num_classes=6, state_size=96, hd1=info["hd1"], hd2=info["hd2"], nrd=info["nrd"],
                dropout_rate=info.get("dropout", 0.0))
model.load_state_dict(torch.load(f"weights/p002-t000_{a.model_id}_e{a.epoch:05d}.pth",
                                 weights_only=False, map_location="cpu"))
model.eval()
if a.fp32:
    model.dtype = torch.float32
elif dev.type == "cuda":
    model.half(); model.dtype = torch.float16
else:
    model.dtype = torch.float32
model.to(dev)

S = Searcher(model=model, all_moves=moves, V0=V0, device=dev)
v0h = state2hash(V0.unsqueeze(0), S.hash_vec)[0]
print("pred(V0) =", S.pred_d(V0.unsqueeze(0).to(torch.int8))[0].item())
nbr = S.get_neighbors(V0.unsqueeze(0).to(torch.int8))[0]
print("pred(neighbours of V0): min %.3f max %.3f" % tuple(
    (lambda v: (v.min().item(), v.max().item()))(S.pred_d(nbr)[0].float())))

state = torch.load(f"datasets/p002-t000-{a.dataset}.pt", weights_only=False, map_location=dev)[a.idx]
states = state.unsqueeze(0).clone()
bad = torch.tensor([], dtype=torch.int64, device=dev)
log = deque(maxlen=4)
seen = deque(maxlen=6)  # hashes of the last few beams, for overlap
t0 = time.time()
for j in range(a.num_steps):
    # replicate do_greedy_step, keeping intermediates
    n = states.size(0)
    idx0 = torch.arange(n, device=dev).repeat_interleave(S.n_gens)
    mv = torch.arange(S.n_gens, device=dev).repeat(n)
    nh = torch.empty(mv.size(0), dtype=torch.int64, device=dev)
    for i in range(0, n, S.batch_size):
        nb = S.get_neighbors(states[i:i + S.batch_size]).flatten(end_dim=1)
        nh[i * S.n_gens:(i + S.batch_size) * S.n_gens] = state2hash(nb, S.hash_vec, S.batch_size)
    v0_generated = bool((nh == v0h).any())
    idx1 = S.get_unique_hashed_states_idx(nh, bad)
    val = torch.empty(idx1.size(0), dtype=torch.float16, device=dev)
    for i in range(0, idx1.size(0), S.batch_size):
        bs = S.apply_move(states[idx0[idx1[i:i + S.batch_size]]], mv[idx1[i:i + S.batch_size]])
        val[i:i + S.batch_size] = S.pred_d(bs)[0]
    order = torch.argsort(val)
    idx2 = order[:a.B]
    new = torch.empty(idx2.size(0), 96, dtype=states.dtype, device=dev)
    for i in range(0, idx2.size(0), S.batch_size):
        new[i:i + S.batch_size] = S.apply_move(states[idx0[idx1[idx2[i:i + S.batch_size]]]],
                                               mv[idx1[idx2[i:i + S.batch_size]]])
    v0_rank = None
    if v0_generated:
        pos = (nh[idx1] == v0h).nonzero()
        if len(pos):
            v0_rank = (order == pos[0, 0]).nonzero()[0, 0].item()
    states = new
    vsel = val[idx2].float()
    cutoff = val[idx2[-1]]
    ties_total = int((val == cutoff).sum()) if idx1.size(0) > a.B else 0
    ties_kept = int((val[idx2] == cutoff).sum()) if idx1.size(0) > a.B else 0
    h = state2hash(states, S.hash_vec)
    overlap = [round(torch.isin(h, x).float().mean().item(), 3) for x in list(seen)[::-1]]
    seen.append(h)
    exact_unique = torch.unique(states, dim=0).size(0)
    log.append(h)
    solved = bool((states == V0).all(dim=1).any())
    stag = j > 3 and S.check_stagnation(log)
    print(f"step {j:3d} cand {idx1.size(0):9d} beam {states.size(0):8d} uniq {exact_unique:8d} "
          f"y[min/med/max] {vsel.min():6.2f}/{vsel.median():6.2f}/{vsel.max():6.2f} "
          f"ties@cut {ties_kept}/{ties_total} V0gen {int(v0_generated)} V0rank {v0_rank} "
          f"overlap(prev..) {overlap} stag {int(stag)} t {time.time() - t0:6.0f}s", flush=True)
    if solved:
        print(f"SOLVED at step {j}")
        break
    if stag:
        print("STAGNATION -> would restart with bad hashes")
        break
else:
    print("NOT SOLVED within", a.num_steps)

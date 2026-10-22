import torch
from cube_rl.davi import DaviTrainer, greedy_solve
from cube_rl.encoding import one_hot

# Load model (runs smoothly on cpu, cuda, or mps)
checkpoint_path = "runs/3x3-l40-120k/checkpoint.pt"
trainer = DaviTrainer.from_checkpoint(checkpoint_path, device="cpu")
net = trainer.net.eval()

print(f"Loaded checkpoint: {checkpoint_path}")
print(f"Trained iterations: {trainer.iteration:,} | Target network updates: {trainer.target_updates}\n")

# Quick test: Scramble and test greedy descent
print("--- Quick Test (5 random scrambles, depth 3-5) ---")
states, depths = trainer.engine.random_scrambles(batch=5, max_depth=5, min_depth=3)
solved, steps = greedy_solve(trainer.engine, net, states, max_steps=20)
print(f"Scramble Depths:  {depths.tolist()}")
print(f"Greedy Solved:    {solved.tolist()}")
print(f"Steps to Solve:   {steps.tolist()}\n")

# Depth-by-depth evaluation
print("--- Evaluation Across Depths 1 to 8 ---")
for depth in range(1, 9):
    states, _ = trainer.engine.random_scrambles(batch=20, max_depth=depth, min_depth=depth)
    pred_cost = net(one_hot(states)).mean().item()
    solved_d, steps_d = greedy_solve(trainer.engine, net, states, max_steps=30)
    solve_pct = solved_d.float().mean().item() * 100
    avg_steps = steps_d[solved_d].float().mean().item() if solved_d.any() else 0.0
    print(f"Depth {depth:2d} | Avg Pred Cost: {pred_cost:4.2f} | Solved: {solve_pct:5.1f}% | Avg Steps: {avg_steps:3.1f}")

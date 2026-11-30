#!/usr/bin/env python3
"""REST API server for the AI Rubik's Cube Solver.

Provides endpoints for solving arbitrary cube states and evaluating distance heuristics
using the DAVI trained model checkpoint (runs/3x3-l40-120k/checkpoint.pt).
"""

import os
import sys
from pathlib import Path
from flask import Flask, request, jsonify

# Add repository root to pythonpath
repo_root = Path(__file__).resolve().parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from cube_rl.solver import CubeSolver
from cube_rl.engine import CubeEngine
from cube_rl.search import bwas, net_heuristic
from cube_rl.heuristics import exact_heuristic
from cube_rl.bfs import exact_table
from cube_rl.serve import parse_facelets, solve as solve_2x2
from cube_rl.staged import SearchSettings, StagedSolver
from cube_rl.edge_pairing import EdgePairer
from cube_rl.coords import FACE_ORDER
from cube_rl.davi import DaviTrainer
import numpy as np

app = Flask(__name__)

# Simple CORS support
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response


# Load 3x3 model on startup
CHECKPOINT_PATH = os.environ.get("CUBE_CHECKPOINT", "runs/3x3-l40-120k/checkpoint.pt")
DEVICE = os.environ.get("CUBE_DEVICE", "cpu")

print(f"Loading 3x3 CubeSolver from {CHECKPOINT_PATH} on {DEVICE}...")
solver = CubeSolver.get_instance(CHECKPOINT_PATH, device=DEVICE)
print("3x3 CubeSolver loaded and ready!")

# Load 2x2 solver (checkpoint or exact BFS table fallback)
CHECKPOINT_2X2 = os.environ.get("CUBE_2X2_CHECKPOINT", "runs/2x2-rel08/checkpoint.pt")
engine_2x2 = CubeEngine(2)
heuristic_2x2 = None
if Path(CHECKPOINT_2X2).exists():
    try:
        trainer_2x2 = DaviTrainer.from_checkpoint(CHECKPOINT_2X2, device=DEVICE)
        heuristic_2x2 = net_heuristic(trainer_2x2.net)
        print(f"2x2 solver loaded with neural checkpoint {CHECKPOINT_2X2}")
    except Exception as e:
        print(f"Failed to load {CHECKPOINT_2X2}: {e}")
if heuristic_2x2 is None:
    table_2x2 = exact_table()
    heuristic_2x2 = exact_heuristic(table_2x2)
    print("2x2 solver loaded with exact distance table fallback.")

# Load 4x4 staged solver (centers net -> hand-coded edge pairer -> parity -> oriented 3x3 beam finish)
CENTERS_4X4 = os.environ.get("CUBE_4X4_CENTERS_CHECKPOINT", "runs/4x4-stage1-l40/checkpoint.pt")
PAIRER_DEPTH_4X4 = int(os.environ.get("CUBE_4X4_PAIRER_DEPTH", "3" if DEVICE.startswith("cuda") else "2"))
FINISH_BEAM_WIDTH_4X4 = int(os.environ.get("CUBE_4X4_FINISH_BEAM_WIDTH", "100000" if DEVICE.startswith("cuda") else "4000"))
staged_4x4_checkpoints = {
    "centers": CENTERS_4X4 if Path(CENTERS_4X4).exists() else None,
    "edges": None,
    "finish": CHECKPOINT_PATH if Path(CHECKPOINT_PATH).exists() else None,
}
staged_4x4_pairer = EdgePairer(device=DEVICE, setup_depth=PAIRER_DEPTH_4X4)
staged_4x4_finish_settings = SearchSettings(
    method="beam",
    beam_width=FINISH_BEAM_WIDTH_4X4,
    beam_steps=40,
    time_limit=60.0,
)
staged_4x4 = StagedSolver.from_checkpoints(
    **staged_4x4_checkpoints,
    device=DEVICE,
    edge_pairer=staged_4x4_pairer,
    finish_settings=staged_4x4_finish_settings,
)
print(
    f"4x4 StagedSolver loaded (centers={staged_4x4_checkpoints['centers']}, "
    f"edges=EdgePairer(depth={PAIRER_DEPTH_4X4}), finish={staged_4x4_checkpoints['finish']}, "
    f"finish_beam={FINISH_BEAM_WIDTH_4X4})"
)



@app.route("/api/status", methods=["GET"])
def get_status():
    """Health check and model metadata."""
    return jsonify({
        "status": "online",
        "checkpoint": str(solver.checkpoint_path),
        "iterations": solver.trainer.iteration,
        "target_updates": solver.trainer.target_updates,
        "device": str(solver.device),
        "num_stickers": solver.engine.num_stickers,
        "num_moves": solver.engine.num_moves,
        "staged_4x4": {
            "centers": staged_4x4_checkpoints["centers"] is not None,
            "edges": "pairer",
            "pairer_setup_depth": PAIRER_DEPTH_4X4,
            "finish": staged_4x4_checkpoints["finish"] is not None,
            "finish_search": "beam",
        },
    })


@app.route("/api/evaluate", methods=["POST", "OPTIONS"])
def evaluate():
    """Predict heuristic cost-to-go for a 54-integer facelet state."""
    if request.method == "OPTIONS":
        return "", 204

    data = request.get_json(force=True, silent=True) or {}
    facelets = data.get("facelets")
    if not facelets or len(facelets) != 54:
        return jsonify({"error": "Invalid input: 'facelets' must be a list of 54 color integers (0-5)."}), 400

    try:
        cost = solver.evaluate(facelets)
        return jsonify({
            "success": True,
            "predicted_cost": round(cost, 2),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/solve", methods=["POST", "OPTIONS"])
def solve():
    """Solve cube state and return sequence of moves."""
    if request.method == "OPTIONS":
        return "", 204

    data = request.get_json(force=True, silent=True) or {}
    facelets = data.get("facelets")
    moves_history = data.get("moves")

    # 2x2 solve request: facelets is a string of 24 face letters
    if isinstance(facelets, str) and len(facelets) == 24:
        try:
            sol = solve_2x2(engine_2x2, heuristic_2x2, facelets)
            sol["success"] = True
            sol["time_ms"] = round(sol["seconds"] * 1000, 2)
            sol["steps"] = len(sol["moves"])
            sol["method_used"] = "BWAS (2x2)"
            return jsonify(sol)
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    # 4x4 solve request: 96 ints (0-5) or 96 face letters (U..B)
    if facelets is not None and len(facelets) == 96:
        try:
            if isinstance(facelets, str):
                state_4x4 = parse_facelets(facelets, staged_4x4.engine4).cpu().numpy()
            else:
                state_4x4 = np.asarray(facelets, dtype=np.uint8)
                if state_4x4.shape != (96,) or np.any(state_4x4 > 5):
                    raise ValueError("Invalid 4x4 'facelets': expected 96 ints in 0..5.")
            res = staged_4x4.solve(state_4x4)
            total_sec = sum(s.seconds for s in res.stages)
            total_nodes = sum(s.nodes for s in res.stages)
            return jsonify({
                "success": res.solved,
                "moves": res.path,
                "steps": len(res.path),
                "seconds": round(total_sec, 3),
                "time_ms": round(total_sec * 1000, 2),
                "expansions": total_nodes,
                "predicted_cost": len(res.path),
                "method_used": "Staged 4x4 (Pairer + Beam)",
                "failed_stage": res.failed_stage,
                "stages": [
                    {
                        "name": s.name,
                        "solved": s.solved,
                        "moves": s.path,
                        "nodes": s.nodes,
                        "seconds": round(s.seconds, 3),
                    }
                    for s in res.stages
                ],
            })
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    state = None
    if facelets:
        if len(facelets) != 54:
            return jsonify({"error": "Invalid 'facelets': must have exactly 54 color IDs (0-5) or 24 face letters for 2x2."}), 400
        state = facelets
    elif moves_history is not None:
        # Generate state from sequence of moves starting from solved
        state_tensor = solver.engine.apply_sequence(solver.engine.solved(), moves_history)
        state = state_tensor[0].cpu().numpy().tolist()
    else:
        return jsonify({"error": "Missing input: provide 'facelets' (54 ints or 24 letters) or 'moves' list."}), 400

    method = data.get("method", "auto")
    max_steps = int(data.get("max_steps", 35))
    weight = float(data.get("weight", 1.2))
    max_expansions = int(data.get("max_expansions", 1500))

    try:
        result = solver.solve(
            state,
            method=method,
            max_steps=max_steps,
            weight=weight,
            max_expansions=max_expansions,
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"Starting Rubik's AI Solver Server on http://127.0.0.1:{port}...")
    app.run(host="127.0.0.1", port=port, debug=False)

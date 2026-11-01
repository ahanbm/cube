import pytest
from cube_rl.solver import simplify_moves, CubeSolver
from server import app


def test_simplify_moves_identity_and_combining():
    assert simplify_moves([]) == []
    assert simplify_moves(["R"]) == ["R"]
    assert simplify_moves(["R", "R"]) == ["R2"]
    assert simplify_moves(["R", "R'"]) == []
    assert simplify_moves(["R", "R", "R"]) == ["R'"]
    assert simplify_moves(["R", "R", "R", "R"]) == []


def test_simplify_moves_commuting():
    # Commuting moves on opposite faces should simplify through each other
    assert simplify_moves(["R", "L", "R'"]) == ["L"]
    assert simplify_moves(["U", "D", "U", "D"]) == ["U2", "D2"]
    assert simplify_moves(["F", "B", "F'", "B'"]) == []


def test_cube_solver_already_solved():
    solver = CubeSolver.get_instance("runs/3x3-l40-120k/checkpoint.pt", device="cpu")
    solved_state = solver.engine.solved()
    res = solver.solve(solved_state[0].cpu().numpy().tolist(), method="auto")
    assert res["success"] is True
    assert res["moves"] == []
    assert res["steps"] == 0


def test_cube_solver_shallow_solve():
    solver = CubeSolver.get_instance("runs/3x3-l40-120k/checkpoint.pt", device="cpu")
    scramble = ["R", "U", "R'"]
    st = solver.engine.apply_sequence(solver.engine.solved(), scramble)
    res = solver.solve(st[0].cpu().numpy().tolist(), method="auto")
    assert res["success"] is True
    # Verify the returned moves actually solve the cube
    final_st = solver.engine.apply_sequence(st, res["moves"])
    assert bool(solver.engine.is_goal(final_st)[0])


def test_server_unified_endpoints():
    client = app.test_client()

    # Status check
    status_res = client.get("/api/status")
    assert status_res.status_code == 200
    assert status_res.get_json()["status"] == "online"

    # 3x3 solve
    res3 = client.post("/api/solve", json={"moves": ["R", "U", "R'"]})
    assert res3.status_code == 200
    data3 = res3.get_json()
    assert data3["success"] is True
    assert len(data3["moves"]) > 0

    # 2x2 solve (solved state)
    res2_solved = client.post("/api/solve", json={"facelets": "UUUUDDDDFFFFBBBBLLLLRRRR"})
    assert res2_solved.status_code == 200
    data2_solved = res2_solved.get_json()
    assert data2_solved["success"] is True
    assert data2_solved["moves"] == []

    # 2x2 solve (scrambled)
    res2_scramble = client.post("/api/solve", json={"facelets": "ULUFDRDDBLLLRUURFDFFBRBB"})
    assert res2_scramble.status_code == 200
    data2_scramble = res2_scramble.get_json()
    assert data2_scramble["success"] is True
    assert len(data2_scramble["moves"]) > 0

import json
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("torch")  # the test-set files are torch tensors

from cube_rl import eval_4x4  # noqa: E402
from cube_rl.cayley import cayley_moves, load_states, our_turns  # noqa: E402
from cube_rl.coords import solved_state  # noqa: E402
from cube_rl.eval_4x4 import (  # noqa: E402
    OUR_TEST_SET,
    evaluate,
    load_test_set,
    make_our_test_set,
    solved_any_orientation,
    summarise,
)
from cube_rl.moves import apply_sequence, move_table  # noqa: E402
from cube_rl.notation import inverse_sequence  # noqa: E402

SOLVED = solved_state(4)
TABLE = move_table(4)


# --- test sets --------------------------------------------------------------------


def test_our_test_set_file_matches_its_recipe():
    assert np.array_equal(load_test_set("ours"), make_our_test_set(**OUR_TEST_SET))


def test_our_test_set_is_in_cayleypy_format():
    raw = load_states("p002-t000-ours")
    santa = load_states("p002-t000-santa")
    assert raw.shape == (100, 96) and raw.dtype == santa.dtype
    assert set(np.unique(raw)) == set(np.unique(santa))


@pytest.mark.parametrize("name, size", [("santa", 43), ("rnd", 100), ("ours", 100)])
def test_test_sets_are_full_colourings_and_scrambled(name, size):
    states = load_test_set(name)
    assert states.shape == (size, 96)
    assert (np.apply_along_axis(np.bincount, 1, states, minlength=6) == 16).all()
    assert len({s.tobytes() for s in states}) == size
    assert not any(solved_any_orientation(s) for s in states)


# --- checking solutions -----------------------------------------------------------


def scramble(tokens):
    return apply_sequence(SOLVED, tokens, TABLE)


def test_a_correct_solution_is_solved_and_counted_in_both_metrics():
    tokens = ["R", "Uw2", "F'", "Rw"]
    [record] = evaluate([scramble(tokens)], [our_turns(inverse_sequence(tokens))], [1.5])
    assert record["solved"] and record["solved_fixed"]
    assert record["our_moves"] == 4
    assert record["uqtm"] == 1 + 4 + 1 + 2


def test_moves_cancel_before_counting():
    tokens = ["R", "U"]
    solution = ["F", "F'"] + inverse_sequence(tokens)
    [record] = evaluate([scramble(tokens)], [our_turns(solution)], [0.0])
    assert record["solved"] and record["our_moves"] == 2 and record["uqtm"] == 2


def test_a_wrong_solution_is_found_but_not_solved():
    [record] = evaluate([scramble(["R", "U"])], [our_turns(["U'"])], [0.0])
    assert record["found"] and not record["solved"]


def test_ending_in_another_orientation_is_solved_but_not_fixed():
    # Rw Lw' turns the whole cube: solved for us, not CayleyPy's single target
    [record] = evaluate([SOLVED], [our_turns(["Rw", "Lw'"])], [0.0])
    assert record["solved"] and not record["solved_fixed"]


def test_summary_averages_lengths_over_solved_cubes_only():
    states = [scramble(["R"]), scramble(["R", "U"]), scramble(["F"])]
    records = evaluate(states, [our_turns(["R'"]), None, our_turns(["R"])], [1.0, 3.0, 2.0])
    s = summarise(records)
    assert (s["cubes"], s["solved"], s["found_but_not_solved"]) == (3, 1, 1)
    assert s["mean_uqtm"] == 1 and s["mean_seconds"] == 2.0 and s["solve_rate"] == round(1 / 3, 4)


# --- CayleyPy run, with test.py faked ---------------------------------------------


def fake_cayley_dir(tmp_path, solutions):
    """A stand-in CayleyPy checkout whose test.py logs the given move-index lists."""
    root = tmp_path / "cayleypy-cube"
    for sub in ("datasets", "logs", ".venv/bin"):
        (root / sub).mkdir(parents=True)
    python = root / ".venv/bin/python"
    python.write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
    python.chmod(0o755)
    entries = [{"test_num": i, "solution_length": None if m is None else len(m), "time": 2.0, "moves": m}
               for i, m in enumerate(solutions)]
    (root / "test.py").write_text(
        "import sys, json\n"
        "a = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
        "log = f\"logs/test_p002-t000-{a['--dataset']}_{a['--model_id']}_{a['--epoch']}_B{a['--B']}.json\"\n"
        f"open(log, 'w').write({json.dumps(json.dumps(entries))})\n"
    )
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["commit", "-q", "--allow-empty", "-m", "fake"], check=True)
    return root


def test_run_cayleypy_converts_and_cleans_up(tmp_path):
    names = list(cayley_moves()[0])
    root = fake_cayley_dir(tmp_path, [[names.index("f0'")], None])
    solutions, seconds, meta = eval_4x4.run_cayleypy(
        "santa", 2, 4096, 150, 2, 0, True, 444, 8192, cayley_dir=root)
    assert solutions[1] is None and seconds == [2.0, 2.0]
    assert solutions[0] == [("z", 3, 3)]  # f0' = our F'
    assert meta["config"]["beam"] == 4096 and meta["hardware"]["device"] == "cpu"
    assert list((root / "datasets").iterdir()) == [] and list((root / "logs").iterdir()) == []


# --- other solvers and the results table ------------------------------------------


@pytest.fixture
def two_cubes(monkeypatch):
    """A two-cube test set: R U, and Rw F2."""
    states = np.stack([apply_sequence(SOLVED, s.split(), TABLE) for s in ("R U", "Rw F2")])
    monkeypatch.setattr(eval_4x4, "load_test_set", lambda name: states)
    return states


def test_score_checks_another_solvers_solutions(two_cubes):
    report = eval_4x4.score("ours", ["U' R'", "R U"], [0.5, 1.5], "staged", config={"model": "v1"})
    assert report["solver"] == "staged" and report["config"] == {"model": "v1"}
    s = report["summary"]
    assert (s["cubes"], s["solved"], s["found_but_not_solved"]) == (2, 1, 1)
    assert report["cubes"][0]["our_moves"] == 2 and report["hardware"]["device"]


def test_score_accepts_missing_solutions_and_rejects_wrong_counts(two_cubes):
    s = eval_4x4.score("ours", [None, "F2 Rw'"], [9.0, 1.0], "tpr")["summary"]
    assert (s["solved"], s["found_but_not_solved"]) == (1, 0)
    with pytest.raises(ValueError):
        eval_4x4.score("ours", ["U' R'"], [0.5], "staged")


def test_score_command_writes_a_report(two_cubes, tmp_path):
    sols = tmp_path / "sols.json"
    sols.write_text(json.dumps([{"moves": "U' R'", "seconds": 0.2}, {"moves": "F2 Rw'", "seconds": 0.3}]))
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exit_:
        eval_4x4.main(["score", "--solver", "staged", "--test-set", "ours",
                       "--solutions", str(sols), "--out", str(out)])
    assert exit_.value.code == 0
    assert json.loads(out.read_text())["summary"]["solved"] == 2


def fake_report(path, solver, test_set, beam=None, uqtm=50.0, seconds=10.0):
    config = {"model_id": 444, "epoch": 8192, "beam": beam} if beam else {"model": "v1"}
    path.write_text(json.dumps({
        "solver": solver, "config": config, "test_set": test_set, "hardware": {"device": "RTX 3090"},
        "summary": {"cubes": 20, "solved": 20, "solve_rate": 1.0, "mean_uqtm": uqtm,
                    "mean_our_moves": uqtm + 10, "mean_seconds": seconds, "median_seconds": seconds},
    }))
    return path


def test_summary_collects_and_sorts_every_report(tmp_path):
    paths = [fake_report(tmp_path / "a.json", "cayleypy", "santa", 262144, 58.0, 60.0),
             fake_report(tmp_path / "b.json", "cayleypy", "santa", 16384, 66.0, 4.0),
             fake_report(tmp_path / "c.json", "staged", "santa", uqtm=80.0, seconds=2.0)]
    rows = eval_4x4.collect(paths)
    assert [(r["solver"], r["beam"]) for r in rows] == [("cayleypy", 16384), ("cayleypy", 262144), ("staged", "")]
    assert rows[0]["model"] == "444/e8192" and rows[2]["model"] == "v1"

    written = eval_4x4.write_summary(rows, tmp_path / "summary")
    lines = (tmp_path / "summary" / "summary.csv").read_text().splitlines()
    assert lines[0].startswith("solver,model,test_set") and len(lines) == 4
    assert "| cayleypy | 444/e8192 | santa | 20 | 16384 |" in written[1].read_text()


def test_score_command_records_where_the_solver_ran(two_cubes, tmp_path):
    sols = tmp_path / "sols.json"
    sols.write_text(json.dumps([{"moves": "U' R'", "seconds": 0.2}, {"moves": None, "seconds": 0.3}]))
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit):
        eval_4x4.main(["score", "--solver", "tpr", "--test-set", "ours", "--solutions", str(sols),
                       "--device", "RTX 3090", "--out", str(out)])
    assert json.loads(out.read_text())["hardware"]["device"] == "RTX 3090"

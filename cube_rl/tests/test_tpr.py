import numpy as np
import pytest

from cube_rl.coords import cubie_centres, solved_state
from cube_rl.moves import apply_sequence, move_table
from cube_rl.tpr import TPR_DIR, make_test_set, parse_tpr, to_tpr, tpr_to_ours

# TPR's own cubie tables, copied from FullCube.java at the pinned commit. Each name
# is a face letter plus a hex position 0-f on that face; faces are 16 apart in URFDLB.
TPR_CENTERS = "u5 u6 ua u9 d5 d6 da d9 f5 f6 fa f9 b5 b6 ba b9 r5 r6 ra r9 l5 l6 la l9"
TPR_EDGES = ("ud f1, u4 l1, u2 b1, ub r1, dd be, d4 le, d2 fe, db re, lb f8, l4 b7, rb b8, r4 f7, "
             "f2 ue, l2 u8, b2 u1, r2 u7, bd de, ld d8, fd d1, rd d7, f4 l7, bb l8, b4 r7, fb r8")
TPR_CORNERS = "uf r0 f3, uc f0 l3, u0 l0 b3, u3 b0 r3, d3 ff rc, d0 lf fc, dc bf lc, df rf bc"


def tpr_index(name: str) -> int:
    return "urfdlb".index(name[0]) * 16 + int(name[1], 16)


def our_stickers(group: str) -> list[int]:
    return [int(tpr_to_ours()[tpr_index(n)]) for n in group.split()]


def test_solved_cube_in_tpr_format():
    assert to_tpr(solved_state(4)) == "".join(face * 16 for face in "URFDLB")


def test_mapping_is_a_permutation():
    assert sorted(tpr_to_ours().tolist()) == list(range(96))


@pytest.mark.parametrize("table,kind", [(TPR_EDGES, "wing"), (TPR_CORNERS, "corner")])
def test_tpr_cubies_land_on_single_cubies_in_our_geometry(table, kind):
    """A wrong face order or a mirrored face would split a TPR cubie across ours."""
    centres = cubie_centres(4)
    outer = {"wing": 2, "corner": 3}[kind]
    for group in table.split(", "):
        stickers = our_stickers(group)
        positions = {tuple(centres[s]) for s in stickers}
        assert len(positions) == 1, f"TPR {kind} {group} spans several of our cubies"
        assert int((np.abs(centres[stickers[0]]) == 3).sum()) == outer


def test_tpr_centers_are_our_center_stickers():
    centres = cubie_centres(4)
    for s in our_stickers(TPR_CENTERS):
        assert int((np.abs(centres[s]) == 3).sum()) == 1


@pytest.mark.parametrize(
    "text,expected",
    [("U  R2 F' ", ["U", "R2", "F'"]),
     ("Uw Rw2 Dw' Bw", ["Uw", "Rw2", "Dw'", "Bw"]),
     ("R U x y2", ["R", "U"]),   # trailing whole-cube rotation dropped
     ("", [])],
)
def test_parse_tpr_output(text, expected):
    assert parse_tpr(text) == expected


def test_test_set_matches_eval_4x4_generation():
    states = make_test_set(3, 50, 0)
    assert states.shape == (3, 96)
    again = make_test_set(3, 50, 0)
    assert np.array_equal(states, again)


built = all((TPR_DIR / f).exists() for f in ("threephase.jar", "twophase.jar", "TprBatch.class"))


@pytest.mark.skipif(not built, reason="TPR not built; run scripts/tpr/setup.sh")
def test_tpr_solutions_replay_to_solved_in_our_engine():
    from cube_rl.tpr import TprSolver, evaluate, summarise

    states = np.stack([apply_sequence(solved_state(4), ["R"], move_table(4))])
    states = np.concatenate([states, make_test_set(5, 200, 1)])
    with TprSolver() as solver:
        records = evaluate(states, solver)
    assert summarise(records)["solved"] == len(states)
    assert records[0]["moves"] == 1


@pytest.mark.skipif(not built, reason="TPR not built; run scripts/tpr/setup.sh")
def test_report_counts_both_metrics(tmp_path, monkeypatch):
    import json

    from cube_rl import eval_4x4
    from cube_rl.tpr import main

    write = eval_4x4.write_report
    monkeypatch.setattr(eval_4x4, "write_report", lambda report, label: write(report, label, tmp_path / "r.json"))
    main(["--count", "2", "--report"])
    summary = json.loads((tmp_path / "r.json").read_text())["summary"]
    assert summary["solved"] == 2
    assert summary["mean_uqtm"] > summary["mean_our_moves"]  # wide and half turns count 2 in UQTM

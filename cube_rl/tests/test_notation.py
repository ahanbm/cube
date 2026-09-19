import pytest

from cube_rl.moves import move_table, standard_tokens
from cube_rl.notation import (
    inverse_sequence,
    inverse_token,
    outer_tokens,
    parse_sequence,
    parse_token,
    stage_move_ids,
    stage_tokens,
    wide_tokens,
)


@pytest.mark.parametrize(
    "raw,expected",
    [("U", "U"), ("U'", "U'"), ("U2", "U2"), ("Uw", "Uw"), ("Uw'", "Uw'"),
     ("u", "Uw"), ("u'", "Uw'"), ("u2", "Uw2"), ("f", "Fw")],
)
def test_token_normalisation(raw, expected):
    assert parse_token(raw) == expected


@pytest.mark.parametrize("raw", ["M", "E", "S", "x", "y'", "z2"])
def test_excluded_moves_explain_themselves(raw):
    with pytest.raises(ValueError, match="not in the move set"):
        parse_token(raw)


@pytest.mark.parametrize("raw", ["", "Q", "U3", "UU", "Uww", "2U"])
def test_garbage_tokens_rejected(raw):
    with pytest.raises(ValueError):
        parse_token(raw)


def test_parse_sequence():
    assert parse_sequence("R U r' U2") == ["R", "U", "Rw'", "U2"]


@pytest.mark.parametrize(
    "token,expected",
    [("U", "U'"), ("U'", "U"), ("U2", "U2"), ("Uw", "Uw'"), ("u", "Uw'")],
)
def test_inverse_token(token, expected):
    assert inverse_token(token) == expected


def test_inverse_sequence_reverses_and_inverts():
    assert inverse_sequence(["R", "U", "F2"]) == ["F2", "U'", "R'"]


@pytest.mark.parametrize("n,expected", [(2, 18), (3, 18), (4, 36)])
def test_standard_move_counts(n, expected):
    assert len(standard_tokens(n)) == expected
    assert len(set(standard_tokens(n))) == expected


def test_three_by_three_tokens_round_trip_into_the_js_move_defs():
    js_move_defs = {
        f"{face}{suffix}" for face in "UDLRFB" for suffix in ("", "'", "2")
    }
    assert set(standard_tokens(3)) == js_move_defs


def test_wide_tokens_appear_only_from_four():
    assert wide_tokens(3) == []
    assert len(wide_tokens(4)) == 18
    assert len(outer_tokens(4)) == 18


def test_finish_stage_excludes_wide_moves():
    assert all("w" not in t for t in stage_tokens(4, "finish"))
    assert len(stage_tokens(4, "finish")) == 18
    assert len(stage_tokens(4, "centers")) == 36


def test_stage_move_ids_index_into_the_table():
    table = move_table(4)
    ids = stage_move_ids(4, "finish", table)
    assert [table.tokens[i] for i in ids] == stage_tokens(4, "finish")


def test_unknown_stage_rejected():
    with pytest.raises(ValueError, match="unknown stage"):
        stage_tokens(4, "nonsense")

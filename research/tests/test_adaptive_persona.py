import copy
import math

import chess
import numpy as np
import pytest
from human_chess.adaptive import FEATURE_NAMES, GATE_NAMES, fit, predict, prepare
from human_chess.persona import build, context, public_view
from human_chess.phase import phase_context


def games():
    return [
        dict(
            id=str(i),
            date=f"2026-10-{i:02}",
            players=["w", "b"],
            fen=chess.STARTING_FEN,
            headers={"White": "White", "Black": "Black", "Result": "1-0", "TimeControl": "7200+30"},
            moves=["e2e4", "e7e5", "g1f3", "b8c6"],
            source="https://database.lichess.org/#broadcasts",
        )
        for i in [1, 2, 3, 4]
    ]


def prepared():
    board = chess.Board()
    moves = [m.uci() for m in board.legal_moves]
    p = build(games(), {"w": {"name": "White"}, "b": {"name": "Black"}}, "2026-10-05")
    ctx = context(p, board.fen(), [], "w", "2026-10-05")
    candidates = [dict(move=u, cp=10 if u == "e2e4" else 0) for u in moves]
    return board, moves, prepare(board, moves, [1 / len(moves)] * len(moves), candidates, ctx)


def test_phase_prior_is_familiarity_aware_and_decays_without_claiming_preparation():
    a = phase_context(0, 100)
    b = phase_context(24, 100)
    c = phase_context(50, 100)
    assert a["engine_prior"] > b["engine_prior"] > c["engine_prior"]
    assert a["engine_prior"] > phase_context(0, 0)["engine_prior"]
    assert a["human_prior"] + a["engine_prior"] == pytest.approx(1)
    assert (
        not a["clock_known"]
        and phase_context(0, 0, 30)["time_pressure"] > phase_context(0, 0, 3600)["time_pressure"]
    )
    assert "not proof" in a["caveat"]
    for value in [True, -1, 2.5]:
        with pytest.raises((TypeError, ValueError)):
            phase_context(value, 0)
    for value in [math.nan, math.inf, -1]:
        with pytest.raises((TypeError, ValueError)):
            phase_context(0, 0, value)


def test_persona_excludes_future_games_and_has_source_linked_public_graph():
    p = build(games() + [games()[0]], {"w": {"name": "White"}}, "2026-10-04")
    assert len(p["profiles"]["w"]["games"]) == 3
    assert p["coverage"]["rejected"] == {"duplicate": 1, "at_or_after_cutoff": 1}
    ctx = context(p, chess.STARTING_FEN, [], "w", "2026-10-04")
    assert ctx["personal"]["n"] == 3 and ctx["population"]["moves"]["e2e4"] == 3
    with pytest.raises(ValueError, match="future"):
        context(p, chess.STARTING_FEN, [], "w", "2026-10-03")
    v = public_view(p)
    assert "positions" not in v["profiles"][0] and "population" not in v
    assert v["profiles"][0]["games"][0]["url"].startswith("https://")
    assert v["model_inputs"][-1]["status"] == "not_observable"


def test_adaptive_full_support_and_unseen_player_fallback():
    _, moves, d = prepared()
    model = dict(
        weights=[0.0] * len(FEATURE_NAMES),
        gate=[0.0] * len(GATE_NAMES),
        profiles={},
        engine_temperature=150.0,
    )
    p, meta = predict(d, model, "new")
    assert len(p) == len(moves) and p.sum() == pytest.approx(1) and np.all(p > 0)
    assert meta["engine_weight"] == pytest.approx(d["phase"]["engine_prior"])
    assert not meta["player_residual"] and meta["status"] == "experimental"
    q, _ = predict(d, model, "new", mode="human")
    assert q == pytest.approx(d["human"])


def test_adaptive_fitting_is_seeded_and_does_not_mutate_training_rows():
    _, moves, d = prepared()
    rows = [
        dict(
            game_id=str(i),
            player="w",
            date="2026-10-04",
            prepared=d,
            target_index=moves.index("e2e4"),
        )
        for i in range(3)
    ]
    before = d["human"].copy()
    a = fit(rows, epochs=2)
    b = fit(rows, epochs=2)
    assert a == b and a["gate"][1] >= 0
    assert np.array_equal(d["human"], before)
    assert "w" in a["profiles"]


def test_persona_unknown_formats_and_illegal_games_are_not_familiarity_evidence():
    a = games()[0]
    bad = copy.deepcopy(a)
    bad["headers"]["TimeControl"] = "unknown"
    illegal = copy.deepcopy(a)
    illegal["moves"] = ["e2e5"]
    p = build([bad, illegal], {"w": {"name": "White"}}, "2026-10-04")
    assert not p["profiles"]["w"]["games"] and not p["population"]

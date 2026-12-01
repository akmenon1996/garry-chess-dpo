import chess
import numpy as np
import pytest

from human_chess.context_forecast import (
    load_prior_games, matchup_counts, pressure_rerank, prior_game, signature,
)


def test_head_to_head_requires_verified_completed_prior_round_and_exact_position(tmp_path):
    pgn = ('[Round "1.1"]\n[WhiteFideId "white"]\n[BlackFideId "black"]\n'
           '[Result "1-0"]\n\n1. d4 d5 1-0\n')
    game = prior_game(pgn)
    p = tmp_path / "head-to-head-1.pgn"
    p.write_text(pgn)
    src = [dict(round=1, sha256=signature(game))]
    assert load_prior_games(tmp_path, src, ["white", "black"], 1) == []
    assert load_prior_games(tmp_path, src, ["white", "else"], 2) == []
    history = load_prior_games(tmp_path, src, ["white", "black"], 2)
    assert matchup_counts(history, chess.Board(), [], "white", "black") == {"d2d4": 1}
    assert not matchup_counts(history, chess.Board(), [], "black", "white")
    board = chess.Board()
    board.push_uci("e2e4")
    assert not matchup_counts(history, board, ["e2e4"], "black", "white")
    p.write_text(pgn.replace("d4 d5", "e4 e5"))
    assert load_prior_games(tmp_path, src, ["white", "black"], 2) == []


def test_context_adjustments_change_move_probabilities_independently():
    board = chess.Board()
    candidates = [{"move": "e2e4", "cp": 0}, {"move": "d2d4", "cp": 200}]
    base = np.array([0.8, 0.2])

    def forecast(clock, margin, counts):
        return pressure_rerank(base, candidates, board, clock, 7200, "40/7200:1800+30",
                               margin, 8, counts)

    neutral, _ = forecast(None, 0, {})
    clock, a = forecast(10, 0, {})
    match, b = forecast(None, -2, {})
    history, c = forecast(None, 0, {"d2d4": 2})
    assert neutral == pytest.approx(base)
    assert clock[0] < neutral[0] and a["clock_temperature"] > 1
    assert match[0] < neutral[0] and b["match_draw_bias"] < 0
    assert history[1] > neutral[1] and c["head_to_head_weight"] == pytest.approx(2/14)
    assert all(p.sum() == pytest.approx(1) for p in (clock, match, history))

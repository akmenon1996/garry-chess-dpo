import json

import chess
import numpy as np
import pytest
from human_chess.experiment import probabilities
from human_chess.features import vectors
from human_chess.model import softmax
from human_chess.signals import export_signals


def sample(clock=None):
    board = chess.Board()
    moves = sorted(m.uci() for m in board.legal_moves)
    candidates = [dict(move=m, cp=30 - i * 4, mate=None, depth=12) for i, m in enumerate(moves)]
    row = dict(
        fen=board.fen(),
        moves=moves,
        candidates=candidates,
        x=vectors(board, candidates, clock),
        human_probs=[1 / 20] * 20,
        player="player",
        clock=clock,
        opponent_clock=1234,
        own_elo=2700,
        opponent_elo=2750,
        turn="white",
        historical_form=dict(residual=0.08, games=40),
    )
    models = {
        mode: dict(
            mode=mode,
            temperature=1.3,
            weights=np.linspace(-0.1, 0.1, 18).tolist(),
            profiles={"player": np.linspace(-0.2, 0.2, 12).tolist()},
        )
        for mode in ["engine", "human", "hybrid", "personal", "clock", "form"]
    }
    forecasts = {m: probabilities(row, v).tolist() for m, v in models.items()}
    forecasts["dsc-150m"] = [1 / 20] * 20
    bundle = dict(
        outcome=dict(
            weights=[[0] * 3] * 8, classes=["white_win", "draw", "black_win"], temperature=1
        ),
        cutoff="2026-11-30",
        game_counts={"player": 10},
    )
    return row, models, forecasts, bundle


def test_lab_components_reconstruct_actual_model_probabilities():
    row, models, forecasts, bundle = sample(300)
    packet = export_signals(row, models, forecasts, bundle)
    for model, parts in packet["components"].items():
        reconstructed = softmax(np.asarray(parts["logit"]) / parts["temperature"])
        assert reconstructed == pytest.approx(forecasts[model])
        assert np.asarray(parts["prior"]) + parts["shared"] + parts["personal"] == pytest.approx(
            parts["logit"]
        )
    assert packet["candidates"][0]["san"] == chess.Board().san(chess.Move.from_uci(row["moves"][0]))
    assert packet["context"]["pressure_feature"] == pytest.approx(1 / 6)
    assert packet["uncertainty"]["dsc-150m"]["effective_choices"] == pytest.approx(20)
    assert packet["uncertainty"]["dsc-150m"]["entropy_bits"] == pytest.approx(np.log2(20))
    assert len(packet["outcome_inputs"]) == 8 and len(packet["feature_names"]) == 18
    assert "dsc-150m" not in packet["components"]


def test_missing_clocks_remain_missing_and_packet_has_no_future_labels_or_private_paths():
    args = sample()
    args[0]["target"] = "e2e4"
    args[0]["result"] = "1-0"
    args[3]["engine_path"] = "/private/path"
    packet = export_signals(*args)
    assert packet["context"]["own_clock_seconds"] is None and packet["context"]["clock_missing"]
    encoded = json.dumps(packet)
    assert "target" not in packet and "result" not in packet
    assert "/private/path" not in encoded and "engine_path" not in encoded


def test_reject_misaligned_feature_rows():
    args = sample()
    args[0]["x"].pop()
    with pytest.raises(ValueError, match="Misaligned"):
        export_signals(*args)

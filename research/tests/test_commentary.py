import json
from types import SimpleNamespace

import chess
import pytest
from human_chess.commentary import context, generate, move_facts, select_evidence


def test_opening_commentary_uses_verified_geometry():
    facts = {f["id"]: f["text"] for f in move_facts(chess.Board(), "e2e4")}
    assert "d5" in facts["center"]
    assert "d3" in facts["line_f1"] and "c4" in facts["line_f1"]
    assert "capture" not in facts and "check" not in facts
    knight = {f["id"]: f for f in move_facts(chess.Board(), "g1f3")}
    assert "develop" in knight and "d4" in knight["center"]["text"]
    with pytest.raises(ValueError, match="legal"):
        move_facts(chess.Board(), "e2e5")


def test_capture_en_passant_and_check_facts():
    board = chess.Board("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1")
    facts = {f["id"]: f["text"] for f in move_facts(board, "e5d6")}
    assert "pawn on d5" in facts["capture"]
    board = chess.Board("7k/8/8/8/8/8/6R1/K7 w - - 0 1")
    assert "check" in {f["id"] for f in move_facts(board, "g2h2")}


def packet():
    return context(
        chess.Board(),
        dict(moves=[]),
        dict(ply=0, moves=["e2e4", "d2d4"], forecasts={"dsc-150m": [0.8, 0.2]}),
        dict(primary_model="dsc-150m", players={}, form={}, cutoff="2026-11-30"),
    )


def response(monkeypatch, content, finish="stop"):
    monkeypatch.setattr(
        "human_chess.commentary.requests.post",
        lambda *a, **k: SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: dict(
                choices=[dict(finish_reason=finish, message=dict(content=json.dumps(content)))],
                usage={"completion_tokens": 12},
            ),
        ),
    )


def test_model_output_can_only_select_supplied_evidence(monkeypatch):
    data, sha, explanations = packet()
    response(monkeypatch, {"e2e4": ["center", "line_f1"], "d2d4": ["center"]})
    result = generate(data, sha, explanations, "http://127.0.0.1:8769")
    assert result["explanations"]["e2e4"]["kind"] == "llm_selected"
    expected = " ".join(
        f["text"] for f in explanations["e2e4"]["facts"] if f["id"] in ["center", "line_f1"]
    )
    assert result["explanations"]["e2e4"]["text"] == expected
    assert result["usage"]["completion_tokens"] == 12
    assert "future" not in data and "pgn" not in data
    assert len(sha) == 64


@pytest.mark.parametrize(
    "bad",
    [
        {"e2e4": ["wins_a_queen"], "d2d4": ["center"]},
        {"e2e4": ["center"]},
        {"e2e4": ["center", "center"], "d2d4": ["center"]},
        {"e2e4": "center", "d2d4": ["center"]},
        {"e2e4": ["center"], "d2d4": ["center"], "g1f3": ["develop"]},
    ],
)
def test_reject_invented_missing_duplicate_or_wrong_move_evidence(monkeypatch, bad):
    data, _, _ = packet()
    response(monkeypatch, bad)
    with pytest.raises(ValueError):
        select_evidence(data, "http://127.0.0.1:8769")


def test_reject_truncated_response(monkeypatch):
    data, _, _ = packet()
    response(monkeypatch, {"e2e4": ["center"], "d2d4": ["center"]}, finish="length")
    with pytest.raises(ValueError, match="Incomplete"):
        select_evidence(data, "http://127.0.0.1:8769")

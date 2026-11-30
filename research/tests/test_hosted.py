import hashlib
import io
import json
import zipfile
from datetime import datetime
from types import SimpleNamespace

import chess
import pytest
from human_chess.hosted import setup, verified_download
from human_chess.live import Ledger, evaluate, position_key
from human_chess.public_state import project


def ledger(tmp_path, mode="live"):
    journal = Ledger(tmp_path / "events.jsonl")
    journal.append("session_start", mode=mode, primary_model="dsc-150m", bundle_sha256="frozen")
    journal.append("snapshot", fen=chess.STARTING_FEN, moves=[], result="*", received_ns=0)
    p = journal.append(
        "prediction",
        mode=mode,
        forecast=dict(
            key=position_key(chess.STARTING_FEN, []),
            ply=0,
            player="1",
            moves=["e2e4", "d2d4"],
            forecasts={"dsc-150m": [0.8, 0.2], "hybrid": [0.2, 0.8]},
            outcome={},
        ),
    )
    return journal, p


def test_public_projection_requires_commit_and_hides_stale_forecast(tmp_path):
    journal, p = ledger(tmp_path)
    assert project(journal.events, "frozen")["current_prediction"] is None
    journal.append("prediction_committed", prediction_seq=p["seq"])
    before = project(journal.events, "frozen")
    assert before["current_prediction"]["models"]["dsc-150m"][0]["san"] == "e4"
    assert before["history"][0]["played"] is None
    journal.append(
        "snapshot", fen=chess.STARTING_FEN, moves=["e2e4"], result="*", received_ns=10**30
    )
    after = project(journal.events, "frozen")
    assert after["current_prediction"] is None
    assert after["history"][0]["played"] == "e4"
    assert after["summary"]["primary_model"] == "dsc-150m"
    assert after["summary"]["primary_metrics"]["top1"] == 1
    assert after["summary"]["models"]["hybrid"]["top1"] == 0
    assert "/Users/" not in json.dumps(after)
    journal.close()


def test_preflight_never_claims_prospective_scores(tmp_path):
    journal, p = ledger(tmp_path, "preflight")
    journal.append("prediction_committed", prediction_seq=p["seq"])
    journal.append(
        "snapshot", fen=chess.STARTING_FEN, moves=["e2e4"], result="*", received_ns=10**30
    )
    assert project(journal.events, "frozen", mode="preflight")["summary"]["scored"] == 0
    journal.close()


def test_current_card_keeps_the_same_compact_persona_context_as_history(tmp_path):
    journal,uncommitted=ledger(tmp_path,'preflight')
    forecast=dict(uncommitted['forecast'],adaptive_context={'engine_weight':.35,'human_weight':.65},
                  persona_context={'player_id':'1','prior_games':36,'cutoff':'2026-11-30'})
    p=journal.append('prediction',mode='preflight',forecast=forecast)
    journal.append('prediction_committed',prediction_seq=p['seq'])
    state=project(journal.events,'frozen','preflight','preflight')
    assert state['current_prediction']['adaptive_context']==state['history'][0]['adaptive_context']
    assert state['current_prediction']['persona_context']==state['history'][0]['persona_context']
    assert state['current_prediction']['adaptive_context']['engine_weight']==.35
    assert state['current_prediction']['persona_context']['prior_games']==36
    journal.close()


def test_progressive_projection_merges_rollouts_and_only_committed_search_versions(tmp_path):
    journal, p = ledger(tmp_path, "preflight")
    journal.append("prediction_committed", prediction_seq=p["seq"])

    def option(uci, san, cp):
        return dict(
            uci=uci,
            san=san,
            white_cp=cp,
            white_mate=None,
            depth=12,
            pv=[],
            human_probability=0.2,
            human_rank=2,
            legal_move_count=20,
        )

    def add(data, commit=True):
        a = journal.append("analysis", prediction_seq=p["seq"], data=data)
        if commit:
            journal.append("analysis_committed", analysis_seq=a["seq"])

    add(dict(engine_options=[option("e2e4", "e4", 20)], search=dict(version=1)))
    add(dict(lines=[{"steps": [], "probability": 0.1}], depth=5, beam_width=3))
    add(dict(engine_options=[option("d2d4", "d4", 30)], search=dict(version=2)))
    add(dict(engine_options=[option("e2e4", "e4", 999)], search=dict(version=99)), False)
    state = project(journal.events, "frozen", "preflight", "preflight")
    analysis = state["analysis"]
    assert len(analysis["engine_history"]) == 2 and analysis["search"]["version"] == 2
    assert (
        analysis["engine_options"][0]["san"] == "d4" and analysis["lines"][0]["probability"] == 0.1
    )
    assert state["current_prediction"]["models"]["dsc-150m"][0]["san"] == "e4"
    assert state["summary"]["scored"] == 0
    journal.close()


def test_evaluation_refuses_primary_change_in_ledger(tmp_path):
    journal, _ = ledger(tmp_path)
    journal.append("session_start", primary_model="other")
    with pytest.raises(ValueError, match="primary"):
        evaluate(journal.events)
    journal.close()


def test_download_fingerprint_rejected_before_write(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "human_chess.hosted.requests.get",
        lambda *a, **k: SimpleNamespace(content=b"corrupt", raise_for_status=lambda: None),
    )
    target = tmp_path / "model"
    with pytest.raises(ValueError, match="fingerprint"):
        verified_download("https://example.invalid", target, "0" * 64)
    assert not target.exists()


def test_frozen_archive_cannot_escape_directory(tmp_path, monkeypatch):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("../escape", "bad")
    raw = stream.getvalue()
    monkeypatch.setattr(
        "human_chess.hosted.requests.get",
        lambda *a, **k: SimpleNamespace(content=raw, raise_for_status=lambda: None),
    )
    config = dict(
        bundle_dir=str(tmp_path / "bundle"),
        bundle_url="https://example.invalid",
        archive_sha256=hashlib.sha256(raw).hexdigest(),
    )
    with pytest.raises(ValueError, match="archive contents"):
        setup(config)
    assert not (tmp_path / "escape").exists()


def test_checkpoint_is_durable_before_public_state_advances(tmp_path, monkeypatch):
    from human_chess.hosted import run

    class RecordingWindow(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 11, 30, 14, tzinfo=tz)

    monkeypatch.setattr("human_chess.hosted.datetime", RecordingWindow)
    root = tmp_path / "bundle"
    root.mkdir()
    raw = b"{}"
    (root / "bundle.json").write_bytes(raw)
    config = dict(bundle_dir=str(root), bundle_sha256=hashlib.sha256(raw).hexdigest())
    monkeypatch.setenv("CHESS_SITE_URL", "https://example.invalid")
    monkeypatch.setenv("CHESS_PUBLISH_TOKEN", "test-only-secret")
    monkeypatch.setattr(
        "human_chess.hosted.requests.get", lambda *a, **k: SimpleNamespace(status_code=404)
    )
    calls = []

    def post(url, **kwargs):
        calls.append(url.rsplit("/", 1)[-1])
        return SimpleNamespace(raise_for_status=lambda: None)

    def recorder(*args, **kwargs):
        journal, prediction = ledger(tmp_path / "session")
        journal.append("prediction_committed", prediction_seq=prediction["seq"])
        result = evaluate(journal.events)
        journal.close()
        return result

    monkeypatch.setattr("human_chess.hosted.requests.post", post)
    monkeypatch.setattr("human_chess.hosted.run_live", recorder)
    run(config, tmp_path / "session", 2)
    assert calls == ["checkpoint", "update"]


def test_public_move_results_match_qualification_and_keep_pre_game_outcome(tmp_path):
    journal, p = ledger(tmp_path)
    p["forecast"]["outcome"] = {"white_win": 0.3, "draw": 0.6, "black_win": 0.1}
    journal.append("prediction_committed", prediction_seq=p["seq"])
    journal.append(
        "snapshot", fen=chess.STARTING_FEN, moves=["e2e4", "e7e5"], result="*", received_ns=10**30
    )
    state = project(journal.events, "frozen")
    first, second = state["move_records"]
    assert first["qualified"] and first["models"]["dsc-150m"]["hit1"]
    assert not first["models"]["hybrid"]["hit1"]
    assert first["models"]["dsc-150m"]["probability"] == 0.8
    assert not second["qualified"] and second["reason"] == "late_or_missing"
    assert first["prediction_key"] == state["history"][0]["key"]
    assert first["after_fen"] == second["before_fen"]
    assert state["pregame_outcome"]["probabilities"]["draw"] == 0.6
    assert state["outcome_forecast"] is None  # Old outcome cannot masquerade as current.
    journal.close()


def test_optional_analysis_requires_own_commit(tmp_path):
    journal, p = ledger(tmp_path)
    journal.append("prediction_committed", prediction_seq=p["seq"])
    extra = journal.append(
        "analysis", prediction_seq=p["seq"], data={"lines": [], "engine_options": []}
    )
    assert project(journal.events, "frozen")["analysis"] is None
    journal.append("analysis_committed", analysis_seq=extra["seq"])
    assert project(journal.events, "frozen")["analysis"]["lines"] == []
    journal.close()


def test_feed_clocks_and_missing_annotations():
    from human_chess.public_state import clocks

    board = chess.Board()
    for uci in ["e2e4", "e7e5", "g1f3"]:
        board.push_uci(uci)
    latest = dict(
        fen=chess.STARTING_FEN,
        moves=["e2e4", "e7e5", "g1f3"],
        result="*",
        utc="now",
        pgn="1. e4 {[%clk 1:59:20]} e5 {[%clk 1:58:30]} 2. Nf3 *",
    )
    value = clocks(latest, board)
    assert value["white_seconds"] is None  # Latest white move has no clock.
    assert value["black_seconds"] == 7110
    assert value["active"] == "black" and value["running"]
    assert clocks(dict(latest, pgn="1. d4 *"), board)["black_seconds"] is None
    assert clocks(dict(latest, pgn=""), board)["white_seconds"] is None
    assert clocks(dict(latest, pgn="", moves=[]), chess.Board())["white_seconds"] == 7200


def test_outcome_rejects_non_probabilities():
    from human_chess.public_state import outcome_view

    for value in [
        {"draw": 1},
        {"white_win": 0.9, "draw": 0.2, "black_win": -0.1},
        {"white_win": float("nan"), "draw": 0.5, "black_win": 0.5},
    ]:
        assert outcome_view(dict(outcome=value, ply=0), "now") is None


def test_commentary_pending_never_holds_up_committed_prediction(tmp_path):
    journal, p = ledger(tmp_path)
    journal.events[0]["commentary_enabled"] = True
    journal.append("prediction_committed", prediction_seq=p["seq"])
    state = project(journal.events, "frozen")
    assert state["current_prediction"]["models"]["dsc-150m"][0]["san"] == "e4"
    assert state["current_prediction"]["commentary_status"] == "pending"
    assert state["current_prediction"]["explanations"]["e2e4"]["kind"] == "verified_facts"
    journal.append("commentary_error", prediction_seq=p["seq"], error="ReadTimeout")
    state = project(journal.events, "frozen")
    assert state["current_prediction"]["commentary_status"] == "unavailable"
    assert state["current_prediction"]["models"]["dsc-150m"][0]["san"] == "e4"
    journal.close()

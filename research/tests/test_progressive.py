import os
import threading
import time

import chess
import pytest
from human_chess.live import Ledger, read_events
from human_chess.progressive import EngineWorker


def test_failed_optional_engine_cannot_interrupt_feed_notification():
    class Broken:
        def stop(self):
            raise RuntimeError("engine already exited")

    worker = object.__new__(EngineWorker)
    worker.condition = threading.Condition()
    worker.current = "old"
    worker.active = ("old", Broken(), {})
    worker.set_current("new")
    assert worker.current == "new" and worker.active is None


@pytest.mark.skipif(not os.environ.get("STOCKFISH"), reason="Real engine required")
def test_progressive_engine_versions_are_independent_committed_and_after_reveal(tmp_path):
    ledger = Ledger(tmp_path / "events.jsonl")
    stop = threading.Event()
    board = chess.Board()
    moves = [m.uci() for m in board.legal_moves]
    s = dict(fen=board.fen(), moves=[])
    f = dict(
        key="root",
        ply=0,
        moves=moves,
        forecasts={"dsc-150m": [1 / len(moves)] * len(moves)},
        primary_model="dsc-150m",
    )
    ledger.append("prediction", forecast=f)
    ledger.append("prediction_committed", prediction_seq=0)
    ledger.append("snapshot", fen=board.fen(), moves=["e2e4"])
    w = EngineWorker(os.environ["STOCKFISH"], ledger, stop, budgets=[(2000, 0.1), (5000, 0.2)])
    try:
        w.set_current("root")
        w.submit(s, f, 0)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if len([e for e in ledger.events if e["kind"] == "analysis_committed"]) == 2:
                break
            time.sleep(0.03)
        events = list(ledger.events)
        assert len([e for e in events if e["kind"] == "analysis_committed"]) == 2
        values = [e["data"] for e in events if e["kind"] == "analysis"]
        assert [v["search"]["version"] for v in values] == [1, 2]
        assert all(v["search"]["after_reveal"] for v in values)
        assert values[-1]["search"]["status"] == "budget_complete"
        assert f["forecasts"]["dsc-150m"] == [1 / len(moves)] * len(moves)
    finally:
        stop.set()
        w.close()
        ledger.close()
    assert len(read_events(tmp_path / "events.jsonl")) >= 7


@pytest.mark.skipif(not os.environ.get("STOCKFISH"), reason="Real engine required")
def test_resume_uses_only_committed_stage_and_keeps_versions_monotonic(tmp_path):
    ledger = Ledger(tmp_path / "resume.jsonl")
    stop = threading.Event()
    board = chess.Board()
    moves = [m.uci() for m in board.legal_moves]
    f = dict(
        key="root",
        ply=0,
        moves=moves,
        forecasts={"dsc-150m": [1 / len(moves)] * len(moves)},
        primary_model="dsc-150m",
    )
    prior = dict(
        search=dict(stage=1, version=1, interrupted=False),
        engine_options=[dict(uci="e2e4", san="e4", white_cp=10, white_mate=None)],
    )
    a = ledger.append("analysis", prediction_seq=100, data=prior)
    ledger.append("analysis_committed", analysis_seq=a["seq"])
    ledger.append(
        "analysis",
        prediction_seq=100,
        data=dict(prior, search=dict(stage=2, version=99, interrupted=False)),
    )
    w = EngineWorker(os.environ["STOCKFISH"], ledger, stop, budgets=[(2000, 0.1), (5000, 0.2)])
    try:
        w.set_current("root")
        w.submit(dict(fen=board.fen(), moves=[]), f, 100)
        deadline = time.monotonic() + 8
        while (
            time.monotonic() < deadline
            and len([e for e in ledger.events if e["kind"] == "analysis_committed"]) < 2
        ):
            time.sleep(0.03)
        committed = {e["analysis_seq"] for e in ledger.events if e["kind"] == "analysis_committed"}
        last = [e for e in ledger.events if e["kind"] == "analysis" and e["seq"] in committed][-1]
        assert last["data"]["search"]["version"] == 2
        assert last["data"]["search"]["stage"] == 2
    finally:
        stop.set()
        w.close()
        ledger.close()

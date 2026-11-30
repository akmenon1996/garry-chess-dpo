import chess
from human_chess.archive import documents
from human_chess.live import Ledger, position_key
from human_chess.public_state import project


def make_ledger(path, mode="live"):
    ledger = Ledger(path)
    ledger.append("session_start", mode=mode, bundle_sha256="frozen", primary_model="dsc-150m")
    s = ledger.append(
        "snapshot", fen=chess.STARTING_FEN, moves=[], result="*", headers={}, received_ns=0
    )
    p = ledger.append(
        "prediction",
        snapshot_seq=s["seq"],
        mode=mode,
        forecast=dict(
            key=position_key(chess.STARTING_FEN, []),
            ply=0,
            moves=["e2e4", "d2d4"],
            forecasts={"dsc-150m": [0.8, 0.2], "hybrid": [0.3, 0.7]},
            outcome={"white_win": 0.3, "draw": 0.5, "black_win": 0.2},
        ),
    )
    return ledger, p


def test_archive_stores_full_distributions_only_after_commit(tmp_path):
    journal, p = make_ledger(tmp_path / "events.jsonl")
    state = project(journal.events, "frozen")
    assert documents(journal.events, state)["evaluations"] == []
    journal.append("prediction_committed", prediction_seq=p["seq"])
    docs = documents(journal.events, project(journal.events, "frozen"))
    assert len(docs["evaluations"]) == 3
    assert docs["evaluations"][0]["probabilities"] == [0.8, 0.2]
    assert len(docs["positions"]) == 1 and len(docs["positions"][0]["board_key"]) == 64
    assert docs["evaluations"][0]["position_id"] == docs["evaluations"][1]["position_id"]
    assert docs["evaluations"][0]["_id"] != docs["evaluations"][1]["_id"]
    assert len(docs["ledger_events"]) == len(journal.events)
    journal.close()


def test_multiple_evaluations_of_same_position_do_not_overwrite(tmp_path):
    a, p = make_ledger(tmp_path / "a.jsonl")
    a.append("prediction_committed", prediction_seq=p["seq"])
    b, q = make_ledger(tmp_path / "b.jsonl")
    b.append("prediction_committed", prediction_seq=q["seq"])
    first = documents(a.events, project(a.events, "frozen"))
    second = documents(b.events, project(b.events, "frozen"))
    assert first["positions"][0]["_id"] == second["positions"][0]["_id"]
    assert first["evaluations"][0]["_id"] != second["evaluations"][0]["_id"]
    assert first["ledger_events"][0]["_id"] != second["ledger_events"][0]["_id"]
    a.close()
    b.close()


def test_game_namespace_and_preflight_qualifications_are_preserved(tmp_path, monkeypatch):
    a, p = make_ledger(tmp_path / "a.jsonl", "preflight")
    a.append("prediction_committed", prediction_seq=p["seq"])
    monkeypatch.setenv("CHESS_GAME_ID", "next-game")
    state = project(a.events, "frozen", "preflight", "preflight")
    docs = documents(a.events, state)
    assert docs["positions"][0]["game_id"] == "next-game"
    assert all(e["mode"] == "preflight" for e in docs["evaluations"])
    assert docs["scores"][0]["summary"]["scored"] == 0
    a.close()

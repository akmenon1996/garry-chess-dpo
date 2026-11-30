import hashlib
import io
import json
import zipfile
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

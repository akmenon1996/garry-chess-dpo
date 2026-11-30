import json
from pathlib import Path

import chess
import numpy as np
import pytest

from human_chess.blend import FIXED_BLEND, blend, evaluation_loss, pressure_context, tactical_rerank
from human_chess.blend_study import evaluate
from human_chess.data import digest
from human_chess.hosted import load_config, recording_bundle
from human_chess.live import Ledger, position_key
from human_chess.public_state import project


GAME = Path(__file__).resolve().parents[1] / "configs/game7-hosted.json"


def test_game_seven_bundle_and_projection(tmp_path, monkeypatch):
    config = load_config(GAME)
    game = config["game"]
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(dict(expected_white=game["black"], expected_black=game["white"],
                                    expected_round="6.1", source="old feed", round_id="old")))
    (tmp_path / "models.json").write_text("{}")
    frozen = digest(path)
    config.update(bundle_dir=str(tmp_path), bundle_sha256=frozen)
    root, fingerprint = recording_bundle(config)
    assert (root, fingerprint) == recording_bundle(config)
    assert fingerprint != frozen and digest(path) == frozen
    derived = json.loads((root / "bundle.json").read_text())
    assert derived["round_id"] == "OZYNuhhF"
    assert derived["expected_white"] == "14205483"
    assert derived["blend_study"]["tactical_weight"] == 0.8
    context = pressure_context(game["standings"], game["black"], game["scheduled_start"])
    assert context["score_margin"] == -2
    assert context["rounds_remaining"] == 8
    with pytest.raises(ValueError, match="Invalid pregame"):
        pressure_context(dict(game["standings"], as_of=game["scheduled_start"]),
                         game["black"], game["scheduled_start"])

    monkeypatch.setenv("CHESS_GAME_ID", game["id"])
    journal = Ledger(tmp_path / "events.jsonl")
    journal.append("session_start", mode="live", primary_model="dsc-150m",
                   standings={game["black"]: context})
    journal.append("snapshot", fen=chess.STARTING_FEN, moves=[], result="*", received_ns=0)
    human, engine = [0.8, 0.2], [0.3, 0.7]
    event = journal.append("prediction", mode="live", forecast=dict(
        key=position_key(chess.STARTING_FEN, []), ply=0, player=game["black"],
        moves=["e2e4", "d2d4"], standings_context=context,
        forecasts={"dsc-150m": human, "engine": engine, FIXED_BLEND: blend(human, engine).tolist()},
    ))
    assert project(journal.events, fingerprint)["current_prediction"] is None
    journal.append("prediction_committed", prediction_seq=event["seq"])
    state = project(journal.events, fingerprint)
    assert state["current_prediction"]["models"][FIXED_BLEND][0]["probability"] == pytest.approx(0.55)
    assert state["standings"][game["black"]]["score_margin"] == -2
    journal.append("snapshot", fen=chess.STARTING_FEN, moves=["e2e4"], result="*",
                   received_ns=10**30)
    assert project(journal.events, fingerprint)["summary"]["models"][FIXED_BLEND]["top1"] == 1
    journal.close()


def test_gate_and_standings_are_evaluated_on_same_event_holdout():
    moves = ["e2e4", "d2d4"]
    roster = ["a", "b"]
    snapshots, rows, events = {}, [], {}
    for i, day in enumerate(("2026-11-01", "2026-11-02")):
        game = str(i)
        events[game] = "train" if i == 0 else "test"
        snapshots[game] = dict(kind="match", scores={"a": 1, "b": 3}, rounds_remaining=3,
                               as_of=f"{day}T10:00:00Z", scheduled_start=f"{day}T12:00:00Z",
                               source="match record")
        for ply, player in enumerate(roster):
            rows.append(dict(game_id=game, date=day, moves=moves, ply=ply, player=player,
                             target=moves[ply], human=[0.9, 0.1],
                             candidates=[dict(move=moves[1], cp=50), dict(move=moves[0], cp=0)]))
    result = evaluate(rows, events, snapshots, ["test"])
    assert result["pressure"]["table"]["status"] == "insufficient_standings"
    assert result["results"]["tactical_reranker"]["overall"]["n"] == 2
    match = result["pressure"]["match"]
    assert match["with_standings"]["overall"]["n"] == match["without_standings"]["overall"]["n"] == 2
    assert np.isfinite(match["with_standings"]["overall"]["nll"])
    with pytest.raises(ValueError, match="Training events"):
        evaluate(rows, events, snapshots, ["train"])

def test_tactical_reranker_can_change_the_first_choice():
    human = [0.60, 0.35, 0.05]
    loss = evaluation_loss([0, 100, -50])
    reranked = tactical_rerank(human, loss, 0.8)
    assert reranked.argmax() == 1
    assert np.all(reranked > 0)
    assert reranked.sum() == pytest.approx(1.0)
    assert tactical_rerank(human, loss, 0) == pytest.approx(human)

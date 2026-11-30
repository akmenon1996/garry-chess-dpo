"""Explicit public projection of committed ledger events; no local paths or credentials."""

from datetime import UTC, datetime

import chess
import numpy as np

from .live import evaluate, position_key


def project(events, bundle_hash, mode="live", status="running"):
    views = [e for e in events if e["kind"] == "snapshot"]
    state = dict(
        schema_version=1,
        match_id="gukesh-sindarov-game-6",
        mode=mode,
        primary_model="dsc-150m",
        status=status,
        bundle_sha256=bundle_hash,
        heartbeat_at=datetime.now(UTC).isoformat(),
        ledger_seq=events[-1]["seq"] if events else 0,
        runner="GitHub-hosted CPU",
        scheduled_start="2026-11-30T14:00:00Z",
        played_moves=[],
        board_fen=chess.STARTING_FEN,
        current_prediction=None,
        history=[],
        summary=dict(observed=0, scored=0, missed=0, models={}),
    )
    if not views:
        return state
    latest = views[-1]
    board = chess.Board(latest["fen"])
    for move in latest["moves"]:
        state["played_moves"].append(board.san(chess.Move.from_uci(move)))
        board.push_uci(move)
    state.update(board_fen=board.fen(), feed_updated_at=latest["utc"], result=latest["result"])
    # Preflight can never acquire prospective scores.
    state["summary"] = evaluate(events, prediction_mode="live")
    if latest["result"] != "*":
        state["status"] = "completed"
    commits = {e["prediction_seq"]: e for e in events if e["kind"] == "prediction_committed"}
    current_key = position_key(latest["fen"], latest["moves"])
    for event in events:
        if event["kind"] != "prediction" or event["seq"] not in commits:
            continue
        f = event["forecast"]
        commit = commits[event["seq"]]
        ply = f["ply"]
        if ply > len(latest["moves"]):
            continue
        prefix = latest["moves"][:ply]
        if f["key"] != position_key(latest["fen"], prefix):
            continue  # Superseded feed branch, preserved in private source ledger.
        before = chess.Board(latest["fen"])
        for move in prefix:
            before.push_uci(move)
        ranked = {}
        for model, probs in f["forecasts"].items():
            ranked[model] = [
                dict(
                    uci=f["moves"][i],
                    san=before.san(chess.Move.from_uci(f["moves"][i])),
                    probability=float(probs[i]),
                )
                for i in np.argsort(-np.asarray(probs), kind="stable")[:3]
            ]
        entry = dict(
            key=f["key"],
            ply=ply,
            commit_seq=commit["seq"],
            committed_at=commit["utc"],
            move_label=str(before.fullmove_number) + ("." if before.turn else "..."),
            top_move=ranked.get("dsc-150m", [{}])[0].get("san"),
            models=ranked,
            played=before.san(chess.Move.from_uci(latest["moves"][ply]))
            if ply < len(latest["moves"])
            else None,
        )
        state["history"].append(entry)
        if f["key"] == current_key and latest["result"] == "*":
            state["current_prediction"] = dict(models=ranked, committed_at=commit["utc"], ply=ply)
    return state

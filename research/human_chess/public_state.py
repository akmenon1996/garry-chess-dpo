"""Explicit public projection of committed ledger events; no local paths or credentials."""

import io
import os
from datetime import UTC, datetime

import chess
import chess.pgn
import numpy as np

from .commentary import grounded
from .live import evaluate, position_key


def clocks(latest, board):
    values = {"white": 7200.0, "black": 7200.0}
    sources = {"white": "initial", "black": "initial"}
    if latest["moves"]:
        values = {"white": None, "black": None}
        sources = {"white": "unavailable", "black": "unavailable"}
    if latest.get("pgn"):
        game = chess.pgn.read_game(io.StringIO(latest["pgn"]))
        if (
            game is not None
            and not game.errors
            and game.board().fen() == latest["fen"]
            and [m.uci() for m in game.mainline_moves()] == latest["moves"]
        ):
            values = {"white": 7200.0, "black": 7200.0}
            sources = {"white": "initial", "black": "initial"}
            cursor = game.board()
            for node in game.mainline():
                color = "white" if cursor.turn else "black"
                seconds = node.clock()
                values[color] = seconds if seconds is not None and seconds >= 0 else None
                sources[color] = "feed" if values[color] is not None else "unavailable"
                cursor.push(node.move)
    elif latest["moves"]:
        values = {"white": None, "black": None}
        sources = {"white": "unavailable", "black": "unavailable"}
    return dict(
        white_seconds=values["white"],
        black_seconds=values["black"],
        sources=sources,
        active="white" if board.turn else "black",
        as_of=latest["utc"],
        running=bool(latest["moves"]) and latest["result"] == "*",
        caveat="Received feed clocks; ticking display is a feed-relative estimate.",
    )


def outcome_view(forecast, committed_at):
    value = forecast.get("outcome")
    if not value or set(value) != {"white_win", "draw", "black_win"}:
        return None
    if (
        not all(np.isfinite(v) and 0 <= v <= 1 for v in value.values())
        or abs(sum(value.values()) - 1) > 1e-6
    ):
        return None
    return dict(
        probabilities=value,
        model="pilot-wdl-baseline",
        calibrated=False,
        ply=forecast["ply"],
        committed_at=committed_at,
        caveat="Experimental outcome model; probabilities are not independently calibrated.",
    )


def project(events, bundle_hash, mode="live", status="running"):
    views = [e for e in events if e["kind"] == "snapshot"]
    state = dict(
        schema_version=1,
        match_id=os.environ.get("CHESS_GAME_ID", "gukesh-sindarov-game-6"),
        mode=mode,
        primary_model="dsc-150m",
        status=status,
        bundle_sha256=bundle_hash,
        heartbeat_at=datetime.now(UTC).isoformat(),
        archive_id=events[0]["session"] if events else None,
        ledger_seq=events[-1]["seq"] if events else 0,
        runner="GitHub-hosted CPU",
        scheduled_start=os.environ.get("CHESS_SCHEDULED_START")
        or (
            "2026-11-30T14:00:00Z"
            if os.environ.get("CHESS_GAME_ID", "gukesh-sindarov-game-6") == "gukesh-sindarov-game-6"
            else None
        ),
        played_moves=[],
        board_fen=chess.STARTING_FEN,
        current_prediction=None,
        history=[],
        move_records=[],
        outcome_forecast=None,
        pregame_outcome=None,
        analysis=None,
        signals=None,
        summary=dict(observed=0, scored=0, missed=0, models={}),
    )
    if events and events[0].get("standings"):
        state["standings"] = events[0]["standings"]
    if not views:
        return state
    latest = views[-1]
    headers = latest.get("headers", {})
    state["player_ids"] = [headers.get("WhiteFideId"), headers.get("BlackFideId")]
    state["players"] = dict(
        white=dict(
            name=headers.get("White", "White"),
            id=headers.get("WhiteFideId"),
            rating=headers.get("WhiteElo"),
        ),
        black=dict(
            name=headers.get("Black", "Black"),
            id=headers.get("BlackFideId"),
            rating=headers.get("BlackElo"),
        ),
    )
    board = chess.Board(latest["fen"])
    for move in latest["moves"]:
        state["played_moves"].append(board.san(chess.Move.from_uci(move)))
        board.push_uci(move)
    state.update(board_fen=board.fen(), feed_updated_at=latest["utc"], result=latest["result"])
    state["clocks"] = clocks(latest, board)
    # Preflight can never acquire prospective scores.
    evaluated = evaluate(events, prediction_mode="live", include_decisions=True)
    decisions = {d["ply"]: d for d in evaluated.pop("decisions", [])}
    state["summary"] = evaluated
    if latest["result"] != "*":
        state["status"] = "completed"
    commits = {e["prediction_seq"]: e for e in events if e["kind"] == "prediction_committed"}
    current_key = position_key(latest["fen"], latest["moves"])
    analysis_commits = {e["analysis_seq"]: e for e in events if e["kind"] == "analysis_committed"}
    analyses = {}
    timelines = {}
    for e in events:
        if e["kind"] != "analysis" or e["seq"] not in analysis_commits:
            continue
        pid = e["prediction_seq"]
        previous = analyses.get(pid)
        merged = dict(previous[0]["data"] if previous else {}, **e["data"])
        if e["data"].get("engine_options"):
            timelines.setdefault(pid, []).append(
                dict(
                    committed_at=analysis_commits[e["seq"]]["utc"],
                    search=e["data"].get("search"),
                    engine_budget=e["data"].get("engine_budget"),
                    options=[
                        {k: v for k, v in o.items() if k != "pv"}
                        for o in e["data"]["engine_options"]
                    ],
                )
            )
        merged["engine_history"] = timelines.get(pid, [])[-16:]
        analyses[pid] = (dict(e, data=merged), analysis_commits[e["seq"]])
    commentary_commits = {
        e["commentary_seq"] for e in events if e["kind"] == "commentary_committed"
    }
    commentary = {
        e["prediction_seq"]: e["data"]
        for e in events
        if e["kind"] == "commentary" and e["seq"] in commentary_commits
    }
    commentary_errors = {e["prediction_seq"] for e in events if e["kind"] == "commentary_error"}
    commentary_sessions = {
        e["session"] for e in events if e["kind"] == "session_start" and e.get("commentary_enabled")
    }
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
            before_fen=before.fen(),
            signal_ref=dict(archive_id=events[0]["session"], key=f["key"])
            if f.get("signals")
            else None,
            prediction_seq=event["seq"],
            outcome=outcome_view(f, commit["utc"]),
            adaptive_context=f.get("adaptive_context"),
            persona_context=f.get("persona_context"),
        )
        if f.get("standings_context") is not None:
            entry["standings_context"] = f["standings_context"]
        if f.get("context_forecast") is not None:
            entry["context_forecast"] = f["context_forecast"]
        extra = analyses.get(event["seq"])
        if extra:
            entry["analysis"] = dict(extra[0]["data"], committed_at=extra[1]["utc"])
            search = entry["analysis"].get("search")
            if search and search.get("status") == "deeper_search_pending":
                failed = any(
                    e["kind"] == "analysis_error"
                    and e.get("prediction_seq") in [None, event["seq"]]
                    for e in events
                )
                ended = state["status"] == "completed" or (
                    events and events[-1]["kind"] == "session_end"
                )
                if failed or ended:
                    entry["analysis"]["search"] = dict(
                        search, status="unavailable" if failed else "stopped"
                    )
        entry["explanations"] = grounded(
            before, ranked, entry.get("analysis"), f.get("human_context")
        )
        selected = commentary.get(event["seq"])
        if selected and selected.get("key") == f["key"]:
            entry["explanations"].update(selected["explanations"])
        entry["commentary_status"] = (
            "ready"
            if selected
            else "unavailable"
            if event["seq"] in commentary_errors
            else "skipped"
            if ply < len(latest["moves"])
            else "pending"
            if event["session"] in commentary_sessions and state["status"] == "running"
            else "unavailable"
            if event["session"] in commentary_sessions
            else "disabled"
        )
        state["history"].append(entry)
        if ply == 0 and state["pregame_outcome"] is None:
            state["pregame_outcome"] = entry["outcome"]
        if f["key"] == current_key and latest["result"] == "*":
            state["current_prediction"] = dict(
                models=ranked,
                committed_at=commit["utc"],
                ply=ply,
                explanations=entry["explanations"],
                commentary_status=entry["commentary_status"],
                adaptive_context=entry.get('adaptive_context'),
                persona_context=entry.get('persona_context'),
                standings_context=entry.get('standings_context'),
                context_forecast=entry.get('context_forecast'),
            )
            state["outcome_forecast"] = entry["outcome"]
            state["analysis"] = entry.get("analysis")
            state["signals"] = f.get("signals")
    cursor = chess.Board(latest["fen"])
    by_prediction = {e["prediction_seq"]: e for e in state["history"]}
    for ply, uci in enumerate(latest["moves"]):
        move = chess.Move.from_uci(uci)
        decision = decisions.get(ply, dict(status="unscored", reason="pre_start", models={}))
        prediction = by_prediction.get(decision.get("prediction_seq"))
        item = dict(
            ply=ply,
            side="white" if cursor.turn else "black",
            move_number=cursor.fullmove_number,
            san=cursor.san(move),
            uci=uci,
            before_fen=cursor.fen(),
            qualified=decision["status"] == "scored",
            reason=decision.get("reason"),
            models=decision["models"],
            prediction_key=prediction["key"] if prediction else None,
        )
        cursor.push(move)
        item["after_fen"] = cursor.fen()
        state["move_records"].append(item)
    return state

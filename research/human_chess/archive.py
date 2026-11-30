"""Versioned MongoDB archive. Public viewing remains available independently."""

import hashlib
import json
import os
import re
from datetime import UTC, datetime

import chess

COLLECTIONS = ("games", "runs", "positions", "evaluations", "commentary", "ledger_events", "scores")
INDEXES = {
    "games": [([("player_ids", 1), ("scheduled_start", -1)], {})],
    "positions": [([("game_id", 1), ("ply", 1)], {}), ([("board_key", 1)], {})],
    "evaluations": [
        ([("position_id", 1), ("model", 1), ("created_at", -1)], {}),
        ([("game_id", 1), ("run_id", 1), ("kind", 1)], {}),
    ],
    "commentary": [([("position_id", 1), ("created_at", -1)], {})],
    "ledger_events": [([("archive_id", 1), ("seq", 1)], {})],
    "runs": [([("game_id", 1), ("mode", 1)], {})],
    "scores": [([("game_id", 1), ("mode", 1)], {})],
}


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def documents(events, state):
    if not events:
        return {}
    start = next(e for e in events if e["kind"] == "session_start")
    archive_id = fingerprint(
        [state["match_id"], state["mode"], start["session"], start["bundle_sha256"]]
    )
    game_id = state["match_id"]
    result = {c: [] for c in COLLECTIONS}
    predictions = {e["seq"]: e for e in events if e["kind"] == "prediction"}
    analyses = {e["seq"]: e for e in events if e["kind"] == "analysis"}
    commentary = {e["seq"]: e for e in events if e["kind"] == "commentary"}
    positions = {}

    def base(event, position_id):
        return dict(
            game_id=game_id,
            archive_id=archive_id,
            run_id=event["session"],
            position_id=position_id,
            source_seq=event["seq"],
            created_at=event["utc"],
            mode=state["mode"],
            bundle_sha256=state["bundle_sha256"],
        )

    for event in events:
        result["ledger_events"].append(
            dict(
                event,
                _id=archive_id + ":" + str(event["seq"]),
                archive_id=archive_id,
                game_id=game_id,
            )
        )
        if event["kind"] == "session_start":
            result["runs"].append(
                dict(event, _id=event["session"], archive_id=archive_id, game_id=game_id)
            )
        if event["kind"] == "prediction_committed":
            prediction = predictions[event["prediction_seq"]]
            f = prediction["forecast"]
            position_id = game_id + ":" + f["key"]
            source = next((e for e in events if e["seq"] == prediction.get("snapshot_seq")), None)
            if source:
                board = chess.Board(source["fen"])
                for move in source["moves"]:
                    board.push_uci(move)
                positions[position_id] = dict(
                    _id=position_id,
                    game_id=game_id,
                    key=f["key"],
                    ply=f["ply"],
                    fen=board.fen(),
                    board_key=fingerprint(board.fen().split()[:4]),
                    prefix=source["moves"],
                )
            for model, probabilities in f["forecasts"].items():
                doc = dict(
                    base(event, position_id),
                    model=model,
                    kind="human_move_policy",
                    moves=f["moves"],
                    probabilities=probabilities,
                    primary=model == state["primary_model"],
                    prediction_seq=prediction["seq"],
                )
                doc["_id"] = fingerprint([archive_id, event["seq"], model, "move"])
                result["evaluations"].append(doc)
            if f.get("signals"):
                doc = dict(
                    base(event, position_id),
                    model="pipeline",
                    kind="input_signals",
                    data=f["signals"],
                )
                doc["_id"] = fingerprint([archive_id, event["seq"], "signals"])
                result["evaluations"].append(doc)
            if f.get("outcome"):
                doc = dict(
                    base(event, position_id),
                    model="pilot-wdl-baseline",
                    kind="outcome",
                    probabilities=f["outcome"],
                    calibrated=False,
                )
                doc["_id"] = fingerprint([archive_id, event["seq"], "outcome"])
                result["evaluations"].append(doc)
        if event["kind"] == "analysis_committed":
            extra = analyses[event["analysis_seq"]]
            f = predictions[extra["prediction_seq"]]["forecast"]
            position_id = game_id + ":" + f["key"]
            for kind, field, model in [
                ("engine_analysis", "engine_options", "stockfish"),
                ("conditional_rollout", "lines", "dsc-150m"),
            ]:
                if field not in extra["data"]:
                    continue
                doc = dict(
                    base(event, position_id),
                    kind=kind,
                    model=model,
                    data=extra["data"].get(field, []),
                    search=extra["data"].get("search"),
                    budget=extra["data"].get("engine_budget")
                    if kind == "engine_analysis"
                    else dict(
                        depth=extra["data"].get("depth"), beam_width=extra["data"].get("beam_width")
                    ),
                )
                doc["_id"] = fingerprint([archive_id, event["seq"], kind])
                result["evaluations"].append(doc)
        if event["kind"] == "commentary_committed":
            extra = commentary[event["commentary_seq"]]
            f = predictions[extra["prediction_seq"]]["forecast"]
            doc = dict(base(event, game_id + ":" + f["key"]), data=extra["data"])
            doc["_id"] = fingerprint([archive_id, event["seq"], "commentary"])
            result["commentary"].append(doc)
    result["positions"] = list(positions.values())
    result["scores"] = [
        dict(
            _id=archive_id,
            game_id=game_id,
            mode=state["mode"],
            summary=state["summary"],
            updated_at=datetime.now(UTC).isoformat(),
        )
    ]
    return result


def connect():
    uri = os.environ.get("MONGODB_URI")
    if not uri:
        return None
    if not uri.startswith("mongodb+srv://"):
        raise ValueError("Atlas SRV URI required")
    database = os.environ.get("MONGODB_DATABASE", "human_chess")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", database):
        raise ValueError("Invalid database name")
    from pymongo import MongoClient

    client = MongoClient(
        uri,
        tls=True,
        tlsAllowInvalidCertificates=False,
        tlsAllowInvalidHostnames=False,
        serverSelectionTimeoutMS=3000,
        connectTimeoutMS=3000,
        socketTimeoutMS=5000,
        retryWrites=True,
        w="majority",
        appname="HumanChessLab",
    )
    try:
        return MongoArchive(client[database])
    except Exception:
        client.close()
        raise


class MongoArchive:
    def __init__(self, database):
        self.database = database
        self.saved = set()
        for collection, indexes in INDEXES.items():
            for keys, options in indexes:
                existing = database[collection].index_information()
                if not any(list(index.get("key", [])) == keys for index in existing.values()):
                    database[collection].create_index(keys, **options)

    def save_personas(self, artifact, artifact_sha):
        """Versioned player history; independent of live-game score documents."""
        marker = "persona:" + artifact_sha
        if marker in self.saved:
            return
        snapshots = self.database["player_context_snapshots"]
        if snapshots.find_one({"_id": artifact_sha}, {"_id": 1}):
            self.saved.add(marker)
            return
        from pymongo import UpdateOne

        profiles = self.database["player_profiles"]
        profiles.create_index([("player_id", 1), ("cutoff", -1)])
        operations = []
        for pid, profile in artifact["profiles"].items():
            row = dict(
                _id=artifact_sha + ":" + pid,
                player_id=pid,
                cutoff=artifact["cutoff"],
                artifact_sha256=artifact_sha,
                data={k: v for k, v in profile.items() if k != "positions"},
                source=artifact["source"],
                license=artifact["license"],
            )
            operations.append(UpdateOne({"_id": row["_id"]}, {"$setOnInsert": row}, upsert=True))
        if operations:
            profiles.bulk_write(operations, ordered=False)
        snapshots.update_one(
            {"_id": artifact_sha},
            {
                "$setOnInsert": dict(
                    cutoff=artifact["cutoff"],
                    coverage=artifact["coverage"],
                    source=artifact["source"],
                    license=artifact["license"],
                    profiles=len(operations),
                )
            },
            upsert=True,
        )
        self.saved.add(marker)

    def save(self, events, state):
        docs = documents(events, state)
        for collection, rows in docs.items():
            for row in rows:
                id = row["_id"]
                cache = collection + ":" + id
                if collection == "scores":
                    self.database[collection].replace_one({"_id": id}, row, upsert=True)
                elif cache not in self.saved:
                    self.database[collection].update_one(
                        {"_id": id}, {"$setOnInsert": row}, upsert=True
                    )
                    self.saved.add(cache)
        game = dict(
            _id=state["match_id"],
            player_ids=state.get("player_ids", []),
            players=state.get("players", {}),
            scheduled_start=state.get("scheduled_start"),
        )
        mode = state["mode"]
        updates = {
            mode: dict(
                status=state["status"],
                summary=state["summary"],
                latest_ply=len(state.get("played_moves", [])),
                published_at=state.get("heartbeat_at"),
                result=state.get("result"),
            )
        }
        if state.get("standings"):
            updates["standings"] = state["standings"]
        self.database.games.update_one(
            {"_id": game["_id"]}, {"$setOnInsert": game, "$set": updates}, upsert=True
        )
        return {c: len(r) for c, r in docs.items()}

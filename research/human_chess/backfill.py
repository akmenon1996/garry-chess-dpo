"""Replay unscored moves from a finalized live record without changing that record."""

import argparse
import io
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import chess.pgn
import numpy as np
import requests

from .hosted import configure_model_inputs, load_config, recording_bundle
from .live import Predictor, snapshot


def compare_source(state, source, game_id, bundle_hash):
    records = state["move_records"]
    if (
        state["status"] != "completed" or state["mode"] != "live"
        or state["match_id"] != game_id or state["bundle_sha256"] != bundle_hash
        or source["result"] != state.get("result") or source["result"] == "*"
        or [row["ply"] for row in records] != list(range(len(source["moves"])))
        or [row["uci"] for row in records] != source["moves"]
    ):
        raise ValueError("Final feed and live ledger must agree before replay")
    return {r["ply"]: r for r in records if not r["qualified"]}


def replay(predictor, pgn, missing):
    source = chess.pgn.read_game(io.StringIO(pgn))
    prefix = chess.pgn.Game()
    headers = ("Event", "Site", "Date", "Round", "White", "Black", "WhiteFideId",
               "BlackFideId", "WhiteElo", "BlackElo", "TimeControl", "Variant")
    prefix.headers.update({key: source.headers[key] for key in headers if key in source.headers})
    prefix.headers["Result"] = "*"
    node = prefix
    moves = []
    starting_board = prefix.board()
    records, totals = [], {}
    for ply, observed in enumerate(source.mainline()):
        if ply in missing:
            forecast = predictor(dict(
                fen=starting_board.fen(), moves=moves.copy(), result="*", pgn=str(prefix),
                headers=dict(prefix.headers),
            ))
            if not forecast:
                raise ValueError(f"Missing replay forecast at ply {ply}")
            board = node.board()
            row = {key: missing[ply][key] for key in ("ply", "uci", "san", "reason", "side", "move_number")}
            target = forecast["moves"].index(row["uci"])
            row["models"] = {}
            for model, probabilities in forecast["forecasts"].items():
                order = np.argsort(-np.asarray(probabilities), kind="stable")
                rank = next(i + 1 for i, index in enumerate(order) if index == target)
                results = row["models"][model] = dict(
                    rank=rank, probability=probabilities[target],
                    choices=[
                        dict(uci=forecast["moves"][index], san=board.san(chess.Move.from_uci(forecast["moves"][index])),
                             probability=probabilities[index])
                        for index in order[:3]
                    ],
                )
                totals.setdefault(model, dict(n=0, top1=0, top3=0))
                totals[model]["n"] += 1
                totals[model]["top1"] += int(results["rank"] == 1)
                totals[model]["top3"] += int(results["rank"] <= 3)
            records.append(row)
        node = node.add_variation(observed.move)
        if observed.clock() is not None:
            node.set_clock(observed.clock())
        moves.append(observed.move.uci())
    if len(records) != len(missing):
        raise ValueError("Replay coverage did not match the live gaps")
    return records, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    game = config["game"]
    root, bundle_hash = recording_bundle(config)
    configure_model_inputs(config)
    site = os.environ["CHESS_SITE_URL"].rstrip("/")
    if not site.startswith("https://"):
        raise ValueError("The publisher requires HTTPS")
    params = dict(game=game["id"])
    state = requests.get(site + "/api/state", params=params, timeout=30)
    state.raise_for_status()
    state = state.json()
    url = f'https://lichess.org/api/broadcast/round/{game["broadcast_round_id"]}.pgn?comments=false&clocks=true'
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    source = snapshot(response.text, json.loads((root / "bundle.json").read_text()))
    missing = compare_source(state, source, game["id"], bundle_hash)
    predictor = Predictor(root)
    try:
        records, totals = replay(predictor, response.text, missing)
    finally:
        predictor.close()
    value = dict(
        schema_version=1, match_id=game["id"], mode="replay", archive_id=state["archive_id"],
        live_ledger_seq=state["ledger_seq"], bundle_sha256=bundle_hash, source=url,
        generated_at=datetime.now(UTC).isoformat(), models=totals, records=records,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(value))
    response = requests.post(site + "/api/backfill", params=params, json=value,
                             headers={"Authorization": "Bearer " + os.environ["CHESS_PUBLISH_TOKEN"]},
                             timeout=30)
    response.raise_for_status()
    print(json.dumps(dict(replayed=len(records), **response.json())), flush=True)


if __name__ == "__main__":
    main()

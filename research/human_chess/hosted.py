"""Portable hosted setup and outbound public dashboard publisher."""

import argparse
import hashlib
import json
import os
import tarfile
import threading
import time
import zipfile
from datetime import UTC, datetime, timedelta
from math import isfinite
from pathlib import Path

import requests

from .blend import pressure_context
from .context_forecast import prior_game, signature
from .data import digest
from .live import read_events, run_live
from .public_state import project


def verified_download(url, destination, sha):
    target = Path(destination)
    if target.exists() and digest(target) == sha:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=(20, 180))
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != sha:
        raise ValueError("Downloaded artifact fingerprint differs")
    temporary = target.with_suffix(target.suffix + ".partial")
    temporary.write_bytes(response.content)
    temporary.replace(target)


def fetch_opponent_game(root, game_id, source):
    directory = root / game_id
    directory.mkdir(exist_ok=True)
    path = directory / f'head-to-head-{source["round"]}.pgn'
    try:
        if path.exists():
            try:
                if signature(prior_game(path.read_text())) == source["sha256"]:
                    return
            except (OSError, ValueError, KeyError):
                pass
        response = requests.get(source["url"], timeout=(10, 15))
        response.raise_for_status()
        if len(response.content) > 50_000 or signature(prior_game(response.text)) != source["sha256"]:
            raise ValueError("Head-to-head source changed")
        temporary = path.with_suffix(".partial")
        temporary.write_text(response.text)
        temporary.replace(path)
    except (OSError, ValueError, KeyError, requests.RequestException) as error:
        print(json.dumps(dict(head_to_head_round=source["round"], status="unavailable",
                              error=type(error).__name__)), flush=True)


def setup(config):
    root = Path(config["bundle_dir"])
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "frozen.zip"
    verified_download(config["bundle_url"], archive, config["archive_sha256"])
    with zipfile.ZipFile(archive) as zipped:
        if set(zipped.namelist()) != {"bundle.json", "models.json"}:
            raise ValueError("Unexpected frozen archive contents")
        for name in ["bundle.json", "models.json"]:
            (root / name).write_bytes(zipped.read(name))
    if digest(root / "bundle.json") != config["bundle_sha256"]:
        raise ValueError("Bundle fingerprint differs")
    b = json.loads((root / "bundle.json").read_text())
    if digest(root / "models.json") != b["models_sha256"]:
        raise ValueError("Legacy comparator fingerprint differs")
    game = config.get("game") or {}
    for source in game.get("head_to_head", []):
        fetch_opponent_game(root, game["id"], source)
    engine = config["engine"]
    path = root / "stockfish.tar.gz"
    verified_download(engine["url"], path, engine["archive_sha256"])
    with tarfile.open(path) as tar:
        stream = tar.extractfile(engine["member"])
        if stream is None:
            raise ValueError("Missing engine executable")
        binary = stream.read()
    if hashlib.sha256(binary).hexdigest() != b["engine_sha256"]:
        raise ValueError("Engine executable fingerprint differs")
    target = Path(b["engine_path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(binary)
    target.chmod(0o755)
    history = config.get("human_history")
    for artifact in config.get("experimental_artifacts", []):
        try:
            verified_download(artifact["url"], artifact["path"], artifact["sha256"])
        except (OSError, ValueError, requests.RequestException) as error:
            print(json.dumps(dict(experimental_status="unavailable", error=type(error).__name__)))
    if history:
        try:
            verified_download(history["url"], history["path"], history["sha256"])
        except (OSError, ValueError, requests.RequestException) as error:
            print(
                json.dumps(dict(human_history="unavailable", error=type(error).__name__)),
                flush=True,
            )
    from chessds_dsc.registry import fetch, resolve

    from .policy import MaiaPolicy

    fetch(resolve("dsc-150m"), cache_dir_=Path(b["challenger"]["cache_dir"]) / "dsc")
    policy = MaiaPolicy(b["checkpoint_dir"], b["policy"]["kind"], "cpu")
    if policy.metadata["checkpoint_sha256"] != b["policy"]["checkpoint_sha256"]:
        raise ValueError("Legacy Maia checkpoint fingerprint differs")
    return dict(
        setup="verified", primary_model=b["primary_model"], bundle_sha256=config["bundle_sha256"]
    )


def recording_bundle(config):
    """Derive a separate event bundle from the verified model bundle."""
    base = Path(config["bundle_dir"])
    fingerprint = config["bundle_sha256"]
    if digest(base / "bundle.json") != fingerprint:
        raise ValueError("Hosted bundle changed")
    game = config.get("game")
    if not game:
        return base, fingerprint
    bundle = json.loads((base / "bundle.json").read_text())
    white, black = game["white"], game["black"]
    if {white, black} != {bundle["expected_white"], bundle["expected_black"]}:
        raise ValueError("Event players differ from the frozen model bundle")
    for player in (white, black):
        pressure_context(game["standings"], player, game["scheduled_start"])
    study = dict(standings=game["standings"], scheduled_start=game["scheduled_start"])
    if "tactical_weight" in game:
        weight = game["tactical_weight"]
        if type(weight) not in (float, int) or not isfinite(weight) or weight < 0:
            raise ValueError("Invalid tactical reranker weight")
        study["tactical_weight"] = weight
    if game.get("head_to_head"):
        study["head_to_head"] = game["head_to_head"]
    bundle.update(
        expected_white=white,
        expected_black=black,
        expected_round=game["round"],
        scheduled_start=game["scheduled_start"],
        source=game["source"],
        round_id=game["broadcast_round_id"],
        blend_study=study,
    )
    root = base / game["id"]
    root.mkdir(exist_ok=True)
    for name, payload in [
        ("bundle.json", json.dumps(bundle, sort_keys=True).encode()),
        ("models.json", (base / "models.json").read_bytes()),
    ]:
        path = root / name
        temporary = path.with_suffix(".partial")
        temporary.write_bytes(payload)
        temporary.replace(path)
    return root, digest(root / "bundle.json")


def load_config(path):
    path = Path(path)
    config = json.loads(path.read_text())
    if parent := config.pop("extends", None):
        config = {**json.loads((path.parent / parent).read_text()), **config}
    return config


def configure_model_inputs(config):
    for variable in ["CHESS_PERSONAS", "CHESS_ADAPTIVE_MODEL"]:
        os.environ.pop(variable, None)
    for artifact in config.get("experimental_artifacts", []):
        if artifact.get("variable") not in ["CHESS_PERSONAS", "CHESS_ADAPTIVE_MODEL"]:
            raise ValueError("Unexpected experimental environment target")
        if Path(artifact["path"]).exists() and digest(artifact["path"]) == artifact["sha256"]:
            os.environ[artifact["variable"]] = artifact["path"]
    os.environ["CHESS_PROGRESSIVE_ENGINE"] = "1" if config.get("progressive_engine") else "0"
    history = config.get("human_history")
    if history and Path(history["path"]).exists() and digest(history["path"]) == history["sha256"]:
        os.environ["CHESS_HUMAN_HISTORY"] = history["path"]
    else:
        os.environ.pop("CHESS_HUMAN_HISTORY", None)


def run(config, output, seconds, mode="live"):
    game = config.get("game")
    end = datetime.fromisoformat(game["recording_end"] if game else "2026-11-30T23:00:00+00:00")
    if mode == "live":
        if game and datetime.now(UTC) < datetime.fromisoformat(game["recording_start"]):
            return dict(status="recording_window_not_open")
        seconds = min(seconds, int((end - datetime.now(UTC)).total_seconds()))
        if seconds <= 0:
            return dict(status="recording_window_passed")
    token = os.environ.get("CHESS_PUBLISH_TOKEN")
    endpoint = os.environ.get("CHESS_SITE_URL", "").rstrip("/")
    if not token or not endpoint.startswith("https://"):
        raise ValueError("Hosted publisher configuration missing")
    if game:
        os.environ["CHESS_GAME_ID"] = game["id"]
        os.environ["CHESS_SCHEDULED_START"] = game["scheduled_start"]
    root, bundle_hash = recording_bundle(config)
    configure_model_inputs(config)
    stop = threading.Event()
    failures = []
    archive = [None]
    personas_saved = [False]
    archive_retry = [0.0]
    durable_seq = [-1]
    path = Path(output) / "events.jsonl"

    if mode == "live":
        response = requests.get(
            endpoint + "/api/checkpoint",
            params={"game": os.environ.get("CHESS_GAME_ID", "gukesh-sindarov-game-6")},
            headers={"Authorization": "Bearer " + token},
            timeout=(10, 30),
        )
        if response.status_code != 404:
            response.raise_for_status()
            raw = response.content
            if hashlib.sha256(raw).hexdigest() != response.headers.get("x-ledger-sha256"):
                raise ValueError("Remote checkpoint digest differs")
            path.parent.mkdir(parents=True, exist_ok=True)
            recovered = path.with_suffix(".recovered")
            recovered.write_bytes(raw)
            saved = read_events(recovered)
            if any(
                e["kind"] == "session_start" and e.get("bundle_sha256") != bundle_hash
                for e in saved
            ):
                raise ValueError("Remote checkpoint belongs to a different frozen bundle")
            local = read_events(path)
            if not local or saved[-1]["seq"] > local[-1]["seq"]:
                recovered.replace(path)
            else:
                recovered.unlink()

    def publish(status="running"):
        events = read_events(path)
        if not events:
            return False
        value = project(events, bundle_hash, mode, status)
        if mode == "live" and events[-1]["seq"] != durable_seq[0]:
            checkpoint = "".join(json.dumps(e) + "\n" for e in events).encode()
            response = requests.post(
                endpoint + "/api/checkpoint",
                params={"game": os.environ.get("CHESS_GAME_ID", "gukesh-sindarov-game-6")},
                data=checkpoint,
                headers={
                    "Authorization": "Bearer " + token,
                    "Content-Type": "application/x-ndjson",
                    "x-ledger-sha256": hashlib.sha256(checkpoint).hexdigest(),
                },
                timeout=(10, 30),
            )
            response.raise_for_status()
            durable_seq[0] = events[-1]["seq"]
        # Recoverable state must be durable before its public projection advances.
        response = requests.post(
            endpoint + "/api/update",
            json=value,
            headers={"Authorization": "Bearer " + token},
            timeout=(10, 20),
        )
        response.raise_for_status()
        # MongoDB is an optional searchable archive, independent of live publication.
        if os.environ.get("MONGODB_URI") and time.monotonic() >= archive_retry[0]:
            try:
                from .archive import connect

                if archive[0] is None:
                    archive[0] = connect()
                persona_path = os.environ.get("CHESS_PERSONAS")
                if persona_path and not personas_saved[0]:
                    persona_sha=digest(persona_path)
                    archive[0].save_personas(
                        json.loads(Path(persona_path).read_text()), persona_sha
                    )
                    count=archive[0].database['player_profiles'].count_documents({'artifact_sha256':persona_sha})
                    print(json.dumps(dict(persona_archive=dict(profiles=count,artifact_sha256=persona_sha))),flush=True)
                    personas_saved[0]=True
                archive[0].save(events, value)
            except Exception as error:
                # Never log driver messages: they may contain connection details.
                print(
                    json.dumps(dict(archive_status="retry_later", error=type(error).__name__)),
                    flush=True,
                )
                archive_retry[0] = time.monotonic() + 60
        return True

    def updater():
        while not stop.wait(5):
            try:
                publish()
            except (ValueError, OSError, requests.RequestException) as error:
                failures.append(type(error).__name__)
                if len(failures) == 1 or len(failures) % 12 == 0:
                    print(
                        json.dumps(dict(publisher_error=type(error).__name__, count=len(failures))),
                        flush=True,
                    )

    thread = threading.Thread(target=updater, daemon=True)
    thread.start()
    result = None
    try:
        result = run_live(root, output, seconds, mode=mode)
        return result
    finally:
        stop.set()
        thread.join(timeout=80)
        if thread.is_alive():
            raise RuntimeError("Publisher did not stop; refusing concurrent final update")
        status = (
            "completed"
            if result and result.get("final_result") in ["1-0", "0-1", "1/2-1/2"]
            else "handoff"
            if mode == "live"
            else "preflight"
        )
        if (
            mode == "live"
            and datetime.now(UTC) >= end - timedelta(minutes=1)
            and status == "handoff"
        ):
            status = "stopped"
        if result is None:
            status = "error"
        # A preflight must verify the entire authenticated hosted publishing path.
        if not publish(status):
            raise ValueError("No durable events available to publish")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("action", choices=["setup", "run"])
    p.add_argument("--out", default="data/hosted/session")
    p.add_argument("--seconds", type=int, default=19000)
    p.add_argument("--mode", choices=["live", "preflight"], default="live")
    a = p.parse_args()
    config = load_config(a.config)
    if a.seconds < 1:
        p.error("seconds must be positive")
    value = setup(config) if a.action == "setup" else run(config, a.out, a.seconds, a.mode)
    print(json.dumps(value))


if __name__ == "__main__":
    main()

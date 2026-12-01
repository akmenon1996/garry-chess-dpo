"""Public-feed-relative prospective validation with durable, hash-chained events."""

import fcntl
import hashlib
import io
import json
import os
import queue
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np
import requests

from .blend import (
    FIXED_BLEND,
    TACTICAL_RERANKER,
    blend,
    evaluation_loss,
    pressure_context,
    tactical_rerank,
)
from .context_forecast import CONTEXT_MODEL, load_prior_games, matchup_counts, pressure_rerank
from .data import digest
from .experiment import outcome_vector, probabilities
from .features import vectors
from .model import softmax
from .policy import MaiaPolicy
from .sequence_eval import add_window, committed_rollouts, timely_lines
from .timecontrol import initial_clock


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def position_key(fen, moves):
    return hashlib.sha256(canonical([fen, moves])).hexdigest()


def read_events(path):
    events = []
    previous = "0" * 64
    if not Path(path).exists():
        return events
    for line in Path(path).open():
        item = json.loads(line)
        signature = item.pop("hash")
        if item["previous"] != previous or hashlib.sha256(canonical(item)).hexdigest() != signature:
            raise ValueError("Corrupt event ledger; do not overwrite")
        item["hash"] = signature
        events.append(item)
        previous = signature
    return events


class Ledger:
    def __init__(self, path, session=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a")
        try:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.events = read_events(path)
        except Exception:
            self.file.close()
            raise
        self.lock = threading.Lock()
        self.session = session or uuid.uuid4().hex

    def append(self, kind, **payload):
        with self.lock:
            item = dict(
                seq=len(self.events),
                session=self.session,
                kind=kind,
                utc=datetime.now(UTC).isoformat(),
                time_ns=time.monotonic_ns(),
                previous=self.events[-1]["hash"] if self.events else "0" * 64,
                **payload,
            )
            item["hash"] = hashlib.sha256(canonical(item)).hexdigest()
            self.file.write(json.dumps(item) + "\n")
            self.file.flush()
            os.fsync(self.file.fileno())
            self.events.append(item)
            return item

    def close(self):
        self.file.close()


def pgn_frames(lines):
    """PGN stream uses a blank line after complete movetext; keep header separator."""
    buffer = []
    movetext = False
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        if line.startswith("[") and movetext:
            yield "\n".join(buffer) + "\n"
            buffer = []
            movetext = False
        if line.strip():
            buffer.append(line)
            if not line.startswith("["):
                movetext = True
        elif movetext:
            yield "\n".join(buffer) + "\n"
            buffer = []
            movetext = False
        elif buffer:
            buffer.append("")
        if sum(map(len, buffer)) > 1_000_000:
            raise ValueError("Oversized PGN frame")
    if buffer and movetext:
        yield "\n".join(buffer) + "\n"


def snapshot(pgn, bundle):
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None or game.errors:
        raise ValueError("Malformed PGN")
    h = game.headers
    if (
        h.get("WhiteFideId") != bundle["expected_white"]
        or h.get("BlackFideId") != bundle["expected_black"]
        or h.get("Round", "").split(".")[0] != bundle["expected_round"].split(".")[0]
    ):
        raise ValueError("Unexpected players or round")
    board = game.board()
    if not board.is_valid() or h.get("Variant", "Standard") != "Standard":
        raise ValueError("Invalid starting board")
    return dict(
        fen=board.fen(),
        moves=[n.move.uci() for n in game.mainline()],
        result=h.get("Result", "*"),
        headers=dict(h),
        pgn=pgn,
        pgn_sha256=hashlib.sha256(pgn.encode()).hexdigest(),
    )


class Predictor:
    def __init__(self, bundle_dir):
        root = Path(bundle_dir)
        self.bundle = json.loads((root / "bundle.json").read_text())
        b = self.bundle
        if (
            digest(root / "models.json") != b["models_sha256"]
            or digest(b["engine_path"]) != b["engine_sha256"]
        ):
            raise ValueError("Frozen model or engine changed")
        self.models = json.loads((root / "models.json").read_text())
        self.challenger = None
        if b.get("challenger"):
            from .challenger_policies import load_policy

            spec = b["challenger"]
            self.challenger = load_policy(spec["spec"], spec["cache_dir"], spec["device"])
            if self.challenger.metadata["checkpoint_sha256"] != spec["checkpoint_sha256"]:
                raise ValueError("Frozen primary checkpoint changed")
            if b.get("primary_model") != spec["spec"]["name"]:
                raise ValueError("Primary model designation differs from checkpoint")
        study = b.get("blend_study") or {}
        self.opponent_games = []
        if study.get("head_to_head"):
            self.opponent_games = load_prior_games(
                root, study["head_to_head"], (b["expected_white"], b["expected_black"]),
                int(b["expected_round"].split(".")[0]),
            )
        self.human_history = None
        self.personas = None
        self.adaptive_model = None
        for variable, attribute in [
            ("CHESS_PERSONAS", "personas"),
            ("CHESS_ADAPTIVE_MODEL", "adaptive_model"),
        ]:
            path = os.environ.get(variable)
            if path:
                try:
                    value = json.loads(Path(path).read_text())
                    if (
                        value.get("schema_version") != 1
                        or value.get("cutoff", "9999") > b["cutoff"]
                    ):
                        raise ValueError("Experimental context extends beyond frozen cutoff")
                    setattr(self, attribute, value)
                    setattr(self, attribute + "_sha256", digest(path))
                except (OSError, ValueError, KeyError):
                    pass
        history_path = os.environ.get("CHESS_HUMAN_HISTORY")
        if history_path:
            try:
                history = json.loads(Path(history_path).read_text())
                if history.get("schema_version") != 1 or history["cutoff"] > b["cutoff"]:
                    raise ValueError("Invalid historical context")
                self.human_history = history
            except (OSError, ValueError, KeyError):
                pass  # Missing commentary context cannot stop forecasting.
        self.policy = MaiaPolicy(b["checkpoint_dir"], b["policy"]["kind"], b["policy"]["device"])
        if self.policy.metadata["checkpoint_sha256"] != b["policy"]["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed")
        self.engine = chess.engine.SimpleEngine.popen_uci(b["engine_path"])
        self.engine.configure({"Threads": 1, "Hash": 32})

    def close(self):
        self.engine.quit()

    def __call__(self, s):
        b = self.bundle
        game = chess.pgn.read_game(io.StringIO(s["pgn"]))
        board = game.board()
        clocks = [initial_clock(b["time_control"])] * 2
        for node in game.mainline():
            side = 0 if board.turn else 1
            board.push(node.move)
            clocks[side] = node.clock()
        if board.is_game_over() or s["result"] != "*":
            return None
        side = 0 if board.turn else 1
        pid = b["expected_white"] if side == 0 else b["expected_black"]
        opp = b["expected_black"] if side == 0 else b["expected_white"]
        info = self.engine.analyse(
            board,
            chess.engine.Limit(nodes=b["nodes"]),
            multipv=board.legal_moves.count(),
            game=object(),
        )
        candidates = [
            dict(
                move=i["pv"][0].uci(),
                cp=i["score"].pov(board.turn).score(mate_score=100000),
                mate=i["score"].pov(board.turn).mate(),
                depth=i.get("depth"),
            )
            for i in info
        ]
        candidates.sort(key=lambda c: (-c["cp"], c["move"]))
        moves = [c["move"] for c in candidates]
        if set(moves) != {m.uci() for m in board.legal_moves}:
            raise ValueError("Incomplete engine candidates")
        row = dict(
            player=pid,
            fen=board.fen(),
            initial_fen=s["fen"],
            known_prefix=s["moves"],
            moves=moves,
            candidates=candidates,
            x=vectors(board, candidates, clocks[side]),
            clock=clocks[side],
            opponent_clock=clocks[1 - side],
            own_elo=b["players"][pid]["rating"],
            opponent_elo=b["players"][opp]["rating"],
            turn="white" if board.turn else "black",
            historical_form=b["form"][pid],
        )
        row["human_probs"] = self.policy.probabilities(
            board.fen(), moves, row["own_elo"], row["opponent_elo"]
        )
        forecasts = {m: probabilities(row, model).tolist() for m, model in self.models.items()}
        if self.challenger is not None:
            position = dict(
                initial_fen=game.board().fen(),
                prefix=s["moves"],
                fen=board.fen(),
                white_elo=b["players"][b["expected_white"]]["rating"],
                black_elo=b["players"][b["expected_black"]]["rating"],
                format="classical",
            )
            forecasts[b["primary_model"]] = self.challenger.probabilities(position, moves)
        study = b.get("blend_study")
        pressure = None
        context_details = None
        if study:
            primary = forecasts[b["primary_model"]]
            forecasts[FIXED_BLEND] = blend(primary, forecasts["engine"]).tolist()
            if "tactical_weight" in study:
                loss = evaluation_loss([candidate["cp"] for candidate in candidates])
                forecasts[TACTICAL_RERANKER] = tactical_rerank(
                    primary, loss, study["tactical_weight"]
                ).tolist()
            pressure = pressure_context(study["standings"], pid, study["scheduled_start"])
            if study.get("head_to_head") and TACTICAL_RERANKER in forecasts:
                counts = matchup_counts(self.opponent_games, board, s["moves"], pid, opp)
                p, context_details = pressure_rerank(
                    forecasts[TACTICAL_RERANKER], candidates, board, clocks[side],
                    clocks[1 - side], b["time_control"], pressure["score_margin"],
                    pressure["rounds_remaining"], counts,
                )
                context_details["head_to_head_games"] = len(self.opponent_games)
                forecasts[CONTEXT_MODEL] = p.tolist()
        outcome = b["outcome"]
        wdl = softmax(outcome_vector(row) @ np.array(outcome["weights"]) / outcome["temperature"])
        from .signals import export_signals

        signal_packet = None
        human_context = None
        if self.human_history:
            from .human_history import lookup

            try:
                human_context = lookup(self.human_history, s, b, row["clock"])
            except (ValueError, KeyError, TypeError):
                pass
        adaptive_context = None
        persona_context = None
        if self.personas:
            try:
                from .persona import context as player_context

                persona_context = player_context(
                    self.personas, s["fen"], s["moves"], pid, b["cutoff"]
                )
                if human_context:
                    own = persona_context["personal"]
                    pop = persona_context["population"]
                    for uci, facts in human_context["facts"].items():
                        from .persona import tendency_fact

                        tendency = tendency_fact(self.personas, pid, board, uci)
                        if tendency:
                            facts.append(tendency)
                        if persona_context["familiarity_indexed"]:
                            facts.append(
                                dict(
                                    id="opening_familiarity",
                                    text=f"This exact move order appears in {pop['n']} recorded classical games; the player's prior sample contains {own['n']} visits and {own['moves'].get(uci, 0)} choices of {board.san(chess.Move.from_uci(uci))}. Familiarity may support preparation, but does not establish it.",
                                    source="player_history",
                                    sources=[
                                        dict(
                                            url=self.personas["source"],
                                            date=self.personas["cutoff"],
                                        )
                                    ],
                                    inference=True,
                                )
                            )
                if self.adaptive_model and b.get("primary_model") in forecasts:
                    from .adaptive import prepare, predict

                    prepared = prepare(
                        board,
                        moves,
                        forecasts[b["primary_model"]],
                        candidates,
                        persona_context,
                        clocks[side],
                        clocks[1 - side],
                    )
                    for name, kind in [
                        ("adaptive-persona", "adaptive"),
                        ("human-persona", "human"),
                    ]:
                        p, details = predict(prepared, self.adaptive_model, pid, kind)
                        forecasts[name] = p.tolist()
                        if kind == "adaptive":
                            adaptive_context = dict(
                                details,
                                persona_artifact_sha256=self.personas_sha256,
                                model_artifact_sha256=self.adaptive_model_sha256,
                            )
                # Keep full count tables private; the public view gets compact coverage only.
                persona_context = {
                    k: v
                    for k, v in persona_context.items()
                    if k not in ["personal", "population", "style"]
                }
                persona_context["artifact_sha256"] = self.personas_sha256
            except (ValueError, KeyError, TypeError):
                pass
        try:
            signal_packet = export_signals(row, self.models, forecasts, b)
            if context_details is not None:
                signal_packet["context_forecast"] = context_details
            signal_packet["adaptive_context"] = adaptive_context
            signal_packet["persona_context"] = persona_context
            if persona_context:
                signal_packet["unavailable"] = [
                    v
                    for v in signal_packet["unavailable"]
                    if v != "Opening familiarity/novelty reference"
                ] + ["Global novelty or private opening preparation"]
            if adaptive_context:
                signal_packet["adaptive_components"] = dict(
                    feature_names=self.adaptive_model["feature_names"],
                    feature_values=prepared["x"].tolist(),
                    shared_weights=self.adaptive_model["weights"],
                    player_weights=self.adaptive_model["profiles"].get(
                        pid, [0.0] * len(self.adaptive_model["weights"])
                    ),
                    gate_names=self.adaptive_model["gate_names"],
                    gate_features=prepared["gate"].tolist(),
                    gate_weights=self.adaptive_model["gate"],
                    human_policy=prepared["human"].tolist(),
                    engine_temperature=self.adaptive_model["engine_temperature"],
                    engine_loss_cp=prepared["loss"].tolist(),
                )
        except Exception:
            signal_packet = None
        return dict(
            **({"standings_context": pressure} if pressure is not None else {}),
            **({"context_forecast": context_details} if context_details is not None else {}),
            adaptive_context=adaptive_context,
            persona_context=persona_context,
            human_context=human_context,
            signals=signal_packet,
            key=position_key(s["fen"], s["moves"]),
            ply=len(s["moves"]),
            player=pid,
            moves=moves,
            forecasts=forecasts,
            primary_model=b.get("primary_model", "hybrid"),
            outcome=dict(zip(outcome["classes"], wdl.tolist(), strict=True)),
            own_clock=clocks[side],
            opponent_clock=clocks[1 - side],
        )


def evaluate(events, prediction_mode="live", min_ply=0, player=None, include_decisions=False):
    primaries = {
        e["primary_model"]
        for e in events
        if e["kind"] == "session_start" and e.get("primary_model")
    }
    if len(primaries) > 1:
        raise ValueError("Cannot mix primary models in one evaluation")
    primary_model = next(iter(primaries), None)
    views = [e for e in events if e["kind"] == "snapshot"]
    if not views:
        return dict(observed=0, scored=0, missed=0, models={})
    final = views[-1]
    initial = len(views[0]["moves"])
    moves = final["moves"]
    fen = final["fen"]
    commits = {e["prediction_seq"]: e for e in events if e["kind"] == "prediction_committed"}
    predictions = {}
    for e in events:
        if e["kind"] == "prediction" and e["seq"] in commits:
            predictions.setdefault(e["forecast"]["key"], []).append((e, commits[e["seq"]]))
    totals = {}
    sequence_scores = {}
    rollouts = committed_rollouts(events)
    outcome_scores = []
    scored = 0
    missed = 0
    corrections = 0
    eligible_total = 0
    decisions = []
    for a, b in zip(views, views[1:], strict=False):
        if b["moves"][: len(a["moves"])] != a["moves"]:
            corrections += 1
    for ply in range(max(initial, min_ply), len(moves)):
        if player is not None:
            white_moves = chess.Board(fen).turn == chess.WHITE
            side_white = white_moves != bool(ply % 2)
            mover = final.get("headers", {}).get("WhiteFideId" if side_white else "BlackFideId")
            if mover != player:
                continue
        eligible_total += 1
        prefix = moves[:ply]
        key = position_key(fen, prefix)
        first = next(
            (
                v
                for v in views
                if v["fen"] == fen and len(v["moves"]) > ply and v["moves"][:ply] == prefix
            ),
            None,
        )
        if first:
            first = min(
                (
                    v
                    for v in views
                    if v["session"] == first["session"]
                    and v["fen"] == fen
                    and len(v["moves"]) > ply
                    and v["moves"][:ply] == prefix
                ),
                key=lambda v: v["received_ns"],
            )
        eligible = [
            (p, c)
            for p, c in predictions.get(key, [])
            if first
            and p.get("mode") == prediction_mode
            and c["session"] == first["session"]
            and c["time_ns"] < first["received_ns"]
        ]
        if not eligible:
            add_window(sequence_scores, moves[ply:ply + 5], [])
            missed += 1
            decisions.append(dict(ply=ply, status="unscored", reason="late_or_missing", models={}))
            continue
        p, c = min(eligible, key=lambda v: v[1]["time_ns"])
        f = p["forecast"]
        add_window(sequence_scores, moves[ply:ply + 5], timely_lines(rollouts[p["seq"]], c, first))
        scored += 1
        target = f["moves"].index(moves[ply])
        decision = dict(ply=ply, status="scored", prediction_seq=p["seq"], models={})
        outcome_class = {"1-0": "white_win", "1/2-1/2": "draw", "0-1": "black_win"}.get(
            final["result"]
        )
        if outcome_class and f.get("outcome"):
            outcome_probs = f["outcome"]
            outcome_scores.append(
                dict(
                    nll=-float(np.log(max(outcome_probs[outcome_class], 1e-15))),
                    brier=sum(
                        (v - float(k == outcome_class)) ** 2 for k, v in outcome_probs.items()
                    ),
                )
            )
        for name, probs in f["forecasts"].items():
            order = np.argsort(-np.array(probs), kind="stable")
            v = totals.setdefault(name, dict(n=0, top1=0, top3=0, nll=0.0))
            v["n"] += 1
            v["top1"] += int(order[0] == target)
            v["top3"] += int(target in order[:3])
            v["nll"] -= float(np.log(max(probs[target], 1e-15)))
            decision["models"][name] = dict(
                hit1=bool(order[0] == target),
                hit3=bool(target in order[:3]),
                probability=float(probs[target]),
            )
        decisions.append(decision)
    for v in totals.values():
        for field in ("top1", "top3", "nll"):
            v[field] /= v["n"]
    return dict(
        prediction_mode=prediction_mode,
        observed=eligible_total,
        min_ply=min_ply,
        player=player,
        scored=scored,
        missed=missed,
        models=totals,
        sequence_scores=sequence_scores,
        primary_model=primary_model,
        primary_metrics=totals.get(primary_model),
        initial_existing_moves=initial,
        final_result=final["result"],
        corrections=corrections,
        outcome_diagnostics=(
            dict(
                n=len(outcome_scores),
                mean_nll=float(np.mean([r["nll"] for r in outcome_scores])),
                mean_brier=float(np.mean([r["brier"] for r in outcome_scores])),
                caveat="Repeated forecasts of one game result; not independent samples or a calibration test.",
            )
            if outcome_scores
            else None
        ),
        qualification=(
            "Predictions durably recorded before first observation on this public feed in the same recording session; not board-time proof."
            if prediction_mode == "live"
            else "Offline replay or preflight only; not prospective validation."
        ),
        **({"decisions": decisions} if include_decisions else {}),
    )


def run_live(bundle_dir, output, max_seconds=28800, mode="live", source=None):
    root = Path(bundle_dir)
    bundle = json.loads((root / "bundle.json").read_text())
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(out / "events.jsonl")
    bundle_hash = digest(root / "bundle.json")
    if any(
        e["kind"] == "session_start" and e.get("bundle_sha256") != bundle_hash
        for e in ledger.events
    ):
        ledger.close()
        raise ValueError("Output ledger belongs to a different frozen bundle")
    stop = threading.Event()
    deep_engine = None
    updates = queue.Queue(maxsize=1)
    study = bundle.get("blend_study")
    metadata = {}
    if study:
        metadata["standings"] = {
            pid: pressure_context(study["standings"], pid, study["scheduled_start"])
            for pid in (bundle["expected_white"], bundle["expected_black"])
        }
    ledger.append(
        "session_start",
        mode=mode,
        bundle_sha256=digest(root / "bundle.json"),
        primary_model=bundle.get("primary_model", "hybrid"),
        source=source or bundle["source"],
        commentary_enabled=bool(os.environ.get("CHESS_COMMENTARY_URL")),
        **metadata,
        runtime_hashes={
            name: digest(Path(__file__).parent / name)
            for name in [
                "live.py",
                "features.py",
                "experiment.py",
                "policy.py",
                "challenger_policies.py",
                "lookahead.py",
                "public_state.py",
                "commentary.py",
                "human_history.py",
                "signals.py",
                "adaptive.py",
                "blend.py",
                "context_forecast.py",
                "sequence_eval.py",
                "persona.py",
                "phase.py",
                "progressive.py",
            ]
        },
    )
    deadline = time.monotonic() + max_seconds

    publish_lock = threading.Lock()
    last_hash = [None]
    last_moves = [None]

    def publish(frame, received, origin="stream"):
        try:
            value = snapshot(frame, bundle)
        except ValueError as error:
            ledger.append("rejected_snapshot", reason=str(error))
            return
        with publish_lock:
            if stop.is_set():
                return
            if (
                origin == "backup"
                and last_moves[0] is not None
                and len(value["moves"]) < len(last_moves[0])
                and last_moves[0][: len(value["moves"])] == value["moves"]
            ):
                ledger.append("stale_snapshot", origin=origin, pgn_sha256=value["pgn_sha256"])
                return
            if value["pgn_sha256"] == last_hash[0]:
                return
            last_hash[0] = value["pgn_sha256"]
            last_moves[0] = value["moves"]
            record = ledger.append("snapshot", received_ns=received, origin=origin, **value)
            if deep_engine:
                deep_engine.set_current(position_key(value["fen"], value["moves"]))
            if updates.full():
                try:
                    updates.get_nowait()
                except queue.Empty:
                    pass
            updates.put_nowait(record)
            if value["result"] != "*":
                stop.set()

    def backup():
        # One public export seeds the scheduled game. A slow fallback catches
        # stream stalls; duplicate snapshots are suppressed before inference.
        url = (
            "https://lichess.org/api/broadcast/round/"
            + bundle["round_id"]
            + ".pgn?comments=false&clocks=true"
        )
        while not stop.is_set() and time.monotonic() < deadline:
            wait = 30
            try:
                response = requests.get(url, timeout=(10, 20))
                response.raise_for_status()
                for frame in pgn_frames(response.text.splitlines()):
                    if not stop.is_set():
                        publish(frame, time.monotonic_ns(), origin="backup")
            except requests.RequestException as error:
                ledger.append("backup_error", error=type(error).__name__)
                if error.response is not None and error.response.status_code == 429:
                    try:
                        wait = max(wait, float(error.response.headers.get("Retry-After", "60")))
                    except ValueError:
                        wait = 60
            except Exception as error:
                ledger.append("backup_error", error=type(error).__name__, message=str(error)[:200])
            stop.wait(min(wait, max(deadline - time.monotonic(), 0)))

    def collector():
        delay = 2
        while not stop.is_set() and time.monotonic() < deadline:
            try:
                with requests.get(
                    source or bundle["source"],
                    stream=True,
                    timeout=(15, 90),
                    headers={"User-Agent": "HumanChessResearch/0.3 public-feed-validation"},
                ) as response:
                    response.raise_for_status()
                    delay = 2
                    for frame in pgn_frames(response.iter_lines(chunk_size=1)):
                        received = time.monotonic_ns()
                        if stop.is_set():
                            break
                        publish(frame, received)
                        if stop.is_set():
                            break
            except requests.RequestException as e:
                ledger.append("feed_error", error=type(e).__name__)
                retry = getattr(e, "response", None)
                wait = delay
                if retry is not None and retry.status_code == 429:
                    try:
                        wait = max(wait, float(retry.headers.get("Retry-After", "60")))
                    except ValueError:
                        wait = 60
                stop.wait(min(wait, max(deadline - time.monotonic(), 0)))
                delay = min(delay * 2, 60)
            except Exception as e:
                ledger.append("collector_error", error=type(e).__name__, message=str(e)[:200])
                stop.set()

    worker = threading.Thread(target=collector, daemon=True)
    worker.start()
    fallback = threading.Thread(target=backup, daemon=True)
    fallback.start()
    predictor = None
    commentator = None
    if os.environ.get("CHESS_COMMENTARY_URL"):
        from .commentary import CommentaryWorker

        commentator = CommentaryWorker(ledger, stop, os.environ["CHESS_COMMENTARY_URL"])
    seen = {e["forecast"]["key"] for e in ledger.events if e["kind"] == "prediction"}
    try:
        predictor = Predictor(root)
        if os.environ.get("CHESS_PROGRESSIVE_ENGINE") == "1":
            from .progressive import EngineWorker

            deep_engine = EngineWorker(bundle["engine_path"], ledger, stop, mode)
            snapshots = {e["seq"]: e for e in ledger.events if e["kind"] == "snapshot"}
            committed = {
                e["prediction_seq"] for e in ledger.events if e["kind"] == "prediction_committed"
            }
            latest = snapshots[max(snapshots)] if snapshots else None
            if latest:
                deep_engine.set_current(position_key(latest["fen"], latest["moves"]))
            # Resume bounded optional work from the durable ledger, never replace a forecast.
            for old in list(ledger.events):
                if (
                    old["kind"] == "prediction"
                    and old["seq"] in committed
                    and old.get("snapshot_seq") in snapshots
                ):
                    if latest and (
                        old["forecast"]["ply"] > len(latest["moves"])
                        or old["forecast"]["key"]
                        != position_key(latest["fen"], latest["moves"][: old["forecast"]["ply"]])
                    ):
                        continue
                    deep_engine.submit(snapshots[old["snapshot_seq"]], old["forecast"], old["seq"])
        while not stop.is_set() and time.monotonic() < deadline:
            try:
                s = updates.get(timeout=min(2, max(deadline - time.monotonic(), 0.01)))
            except queue.Empty:
                continue
            key = position_key(s["fen"], s["moves"])
            if key in seen:
                continue
            forecast = predictor(s)
            if forecast:
                prediction = ledger.append(
                    "prediction", mode=mode, snapshot_seq=s["seq"], forecast=forecast
                )
                # This marker is stamped only AFTER forecast probabilities have been fsynced.
                ledger.append("prediction_committed", prediction_seq=prediction["seq"])
                seen.add(key)
                if deep_engine:
                    deep_engine.set_current(key)
                    deep_engine.submit(s, forecast, prediction["seq"])
                extra = None
                if getattr(predictor, "challenger", None) is not None and updates.empty():
                    from .lookahead import analyze

                    try:
                        extra = analyze(
                            predictor,
                            s,
                            forecast,
                            is_current=lambda: updates.empty() and not stop.is_set(),
                            include_engine=deep_engine is None,
                        )
                        if extra:
                            record = ledger.append(
                                "analysis", mode=mode, prediction_seq=prediction["seq"], data=extra
                            )
                            ledger.append("analysis_committed", analysis_seq=record["seq"])
                    except Exception as error:
                        # Optional analysis cannot invalidate an already committed primary forecast.
                        ledger.append("analysis_error", error=type(error).__name__)
                if commentator:
                    commentator.submit(s, forecast, predictor.bundle, extra, prediction["seq"])
                (out / "summary.json").write_text(
                    json.dumps(evaluate(list(ledger.events)), indent=2)
                )
    except KeyboardInterrupt:
        ledger.append("interrupted")
    finally:
        stop.set()
        if deep_engine:
            deep_engine.close()
        if predictor:
            predictor.close()
        # The collector may block awaiting network input; it is daemonized. Its writes
        # are guarded; leave file open until it exits rather than racing a close.
        if commentator:
            commentator.thread.join(timeout=2)
        worker.join(timeout=0.2)
        fallback.join(timeout=0.2)
        ledger.append("session_end", mode=mode)
        report = evaluate(list(ledger.events), prediction_mode=mode)
        (out / "summary.json").write_text(json.dumps(report, indent=2))
        if (
            not worker.is_alive()
            and not fallback.is_alive()
            and (not commentator or not commentator.thread.is_alive())
            and (not deep_engine or not deep_engine.thread.is_alive())
        ):
            ledger.close()
    return report


def rehearse(bundle_dir, pgn_path, output, positions=20, as_of=None, history_path=None):
    """Prefix-only offline rehearsal; never eligible as prospective evidence."""
    if as_of is None or history_path is None:
        raise ValueError(
            "Retrospective validation requires an explicit as-of date and history source"
        )
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "events.jsonl").exists():
        raise ValueError("Use a fresh rehearsal output directory")
    ledger = Ledger(out / "events.jsonl")
    predictor = Predictor(bundle_dir)
    with open(pgn_path) as src:
        source_game = chess.pgn.read_game(src)
    if source_game is None or source_game.errors:
        raise ValueError("Malformed rehearsal game")
    predictor.bundle = dict(
        predictor.bundle,
        expected_white=source_game.headers["WhiteFideId"],
        expected_black=source_game.headers["BlackFideId"],
    )
    nodes = list(source_game.mainline())
    prefix = chess.pgn.Game()
    prefix.headers.update(source_game.headers)
    prefix.headers["Result"] = "*"
    prefix.headers["Round"] = predictor.bundle["expected_round"]
    # Rehearsal may have opposite colours; preserve identities in a separate local bundle.
    # The board and clock prefixes are reconstructed directly and no future moves
    # are supplied to the predictor. The source file remains available for scoring.
    predictor.bundle["form"] = retrospective_form(predictor.bundle, history_path, as_of)
    node = prefix

    def view():
        text = str(prefix)
        return dict(
            fen=prefix.board().fen(),
            moves=[n.move.uci() for n in prefix.mainline()],
            result=prefix.headers.get("Result", "*"),
            headers=dict(prefix.headers),
            pgn=text,
            pgn_sha256=hashlib.sha256(text.encode()).hexdigest(),
        )

    try:
        ledger.append(
            "session_start",
            mode="replay",
            source_sha256=digest(pgn_path),
            primary_model=predictor.bundle.get("primary_model", "hybrid"),
        )
        first = view()
        ledger.append("snapshot", received_ns=time.monotonic_ns(), **first)
        durations = []
        for observed in nodes[:positions]:
            before = view()
            start = time.monotonic()
            forecast = predictor(before)
            if forecast:
                event = ledger.append("prediction", mode="replay", forecast=forecast)
                ledger.append("prediction_committed", prediction_seq=event["seq"])
                durations.append(time.monotonic() - start)
            node = node.add_variation(observed.move)
            node.comment = observed.comment
            ledger.append("snapshot", received_ns=time.monotonic_ns(), **view())
        if positions is None or positions >= len(nodes):
            prefix.headers["Result"] = source_game.headers.get("Result", "*")
            ledger.append("snapshot", received_ns=time.monotonic_ns(), **view())
        result = evaluate(ledger.events, prediction_mode="replay")
        result["after_first_8_moves"] = evaluate(
            ledger.events, prediction_mode="replay", min_ply=16
        )
        result["by_player"] = {
            pid: evaluate(ledger.events, prediction_mode="replay", player=pid)
            for pid in predictor.bundle["players"]
        }
        result["mean_prediction_seconds"] = sum(durations) / len(durations) if durations else None
        result["max_prediction_seconds"] = max(durations) if durations else None
        result["prospective_scored"] = evaluate(ledger.events)["scored"]
        result["validation_as_of"] = as_of
        result["history_sha256"] = digest(history_path)
        result["form_context"] = predictor.bundle["form"]
        result["original_round"] = source_game.headers.get("Round")
        result["models_sha256"] = predictor.bundle["models_sha256"]
        (out / "summary.json").write_text(json.dumps(result, indent=2))
        return result
    finally:
        predictor.close()
        ledger.close()


def retrospective_form(bundle, history_path, as_of):
    """Reconstruct prior-date form without using the held-out game's result."""
    from datetime import date

    from .history import prior_form

    date.fromisoformat(as_of)
    history = [json.loads(s) for s in open(history_path)]
    history.extend(bundle.get("prior_match_games", []))
    seen = set()
    eligible = []
    for g in history:
        if g["date"] >= as_of or g.get("id") in seen:
            continue
        seen.add(g.get("id"))
        eligible.append(g)
    forms = prior_form(eligible + [dict(date=as_of, players=list(bundle["players"]), headers={})])
    return {pid: forms[(as_of, pid)] for pid in bundle["players"]}

"""All-legal-move features computed strictly before the observed decision."""

import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path

import chess
import chess.engine

from .data import digest

FEATURES = [
    "eval_loss",
    "engine_rank",
    "capture",
    "check",
    "castle",
    "promotion",
    "pawn",
    "knight",
    "bishop",
    "rook",
    "queen",
    "king",
    "forward",
    "centrality",
    "loss_x_pressure",
    "capture_x_pressure",
    "check_x_pressure",
    "loss_x_recent_form",
]
STYLE = slice(2, 14)


def initial_clock(control):
    # Complex staged controls need a dedicated parser; do not fabricate them.
    match = re.fullmatch(r"(\d+)(?:\+(\d+))?", control)
    return float(match[1]) if match else None


def vectors(board, candidates, clock, recent_loss=0.0):
    best = max(c["cp"] for c in candidates)
    pressure = 0.0 if clock is None else 1 / (1 + max(clock, 0) / 60)
    rows = []
    for rank, c in enumerate(candidates):
        m = chess.Move.from_uci(c["move"])
        loss = min(max(best - c["cp"], 0), 2000) / 100
        capture, check = float(board.is_capture(m)), float(board.gives_check(m))
        piece = board.piece_type_at(m.from_square)
        forward = (chess.square_rank(m.to_square) - chess.square_rank(m.from_square)) / 7
        if board.turn == chess.BLACK:
            forward *= -1
        center = (
            3.5
            - abs(chess.square_file(m.to_square) - 3.5)
            + 3.5
            - abs(chess.square_rank(m.to_square) - 3.5)
        ) / 7
        rows.append(
            [
                loss,
                math.log1p(rank),
                capture,
                check,
                float(board.is_castling(m)),
                float(bool(m.promotion)),
                *[float(piece == p) for p in range(1, 7)],
                forward,
                center,
                loss * pressure,
                capture * pressure,
                check * pressure,
                loss * recent_loss / 100,
            ]
        )
    return rows


def extract(
    games_path,
    cohort_csv,
    engine_path,
    out_dir,
    nodes=10000,
    max_positions=None,
    min_ply=16,
    max_per_game=None,
    max_games_per_month=None,
):
    import csv

    people = {p["fide_id"] for p in csv.DictReader(open(cohort_csv))}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(out / "engine-cache.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS analysis (key TEXT PRIMARY KEY, value TEXT)")
    config = dict(
        binary_sha256=digest(engine_path),
        nodes=nodes,
        threads=1,
        hash_mb=32,
        candidates="all_legal",
        features=FEATURES,
        min_ply=min_ply,
    )
    games = sorted(
        (json.loads(line) for line in open(games_path)), key=lambda g: (g["date"], g["id"])
    )
    count = 0
    month_counts = {}
    with (
        chess.engine.SimpleEngine.popen_uci(str(engine_path)) as engine,
        (out / "decisions.jsonl").open("w") as dest,
    ):
        engine.configure({"Threads": 1, "Hash": 32})
        config["engine_id"] = engine.id
        for g in games:
            month = g["date"][:7]
            if (
                max_games_per_month is not None
                and month_counts.get(month, 0) >= max_games_per_month
            ):
                continue
            month_counts[month] = month_counts.get(month, 0) + 1
            board = chess.Board(g["fen"])
            clocks = [initial_clock(g["headers"].get("TimeControl", ""))] * 2
            selected = 0
            for ply, uci in enumerate(g["moves"]):
                side = 0 if board.turn else 1
                pid = g["players"][side]
                if (
                    ply >= min_ply
                    and pid in people
                    and (max_per_game is None or selected < max_per_game)
                ):
                    key = hashlib.sha256(
                        json.dumps([config, g["fen"], g["moves"][:ply]], sort_keys=True).encode()
                    ).hexdigest()
                    cached = db.execute("SELECT value FROM analysis WHERE key=?", (key,)).fetchone()
                    if cached:
                        candidates = json.loads(cached[0])
                    else:
                        # New game token clears hash/history; no future game moves are supplied.
                        info = engine.analyse(
                            board,
                            chess.engine.Limit(nodes=nodes),
                            multipv=board.legal_moves.count(),
                            game=object(),
                        )
                        candidates = [
                            dict(
                                move=i["pv"][0].uci(),
                                cp=i["score"].pov(board.turn).score(mate_score=100000),
                                depth=i.get("depth"),
                                mate=i["score"].pov(board.turn).mate(),
                            )
                            for i in info
                        ]
                        candidates.sort(key=lambda c: (-c["cp"], c["move"]))
                        if {c["move"] for c in candidates} != {m.uci() for m in board.legal_moves}:
                            raise RuntimeError(
                                "Engine did not score all legal moves; increase node budget"
                            )
                        db.execute(
                            "INSERT OR REPLACE INTO analysis VALUES (?,?)",
                            (key, json.dumps(candidates)),
                        )
                        db.commit()
                    row = dict(
                        game_id=g["id"],
                        date=g["date"],
                        player=pid,
                        ply=ply,
                        clock=clocks[side],
                        fen=board.fen(),
                        moves=[c["move"] for c in candidates],
                        candidates=candidates,
                        x=vectors(board, candidates, clocks[side]),
                        target=uci,
                    )
                    dest.write(json.dumps(row) + "\n")
                    count += 1
                    selected += 1
                    if max_positions and count >= max_positions:
                        break
                board.push_uci(uci)
                # A post-move clock belongs only to subsequent predictions.
                clocks[side] = g["clocks"][ply]
            if max_positions and count >= max_positions:
                break
    db.close()
    config.update(
        positions=count,
        games_sha256=digest(games_path),
        cohort_sha256=digest(cohort_csv),
        max_positions=max_positions,
        max_per_game=max_per_game,
        max_games_per_month=max_games_per_month,
    )
    (out / "features.json").write_text(json.dumps(config, indent=2))
    return config

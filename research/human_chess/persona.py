"""Dated, source-linked player records and strictly prior-game model context."""

import hashlib
import json
from collections import Counter
from datetime import date

import chess
import numpy as np

from .human_history import result_for, source_url
from .timecontrol import classify_control

STYLE = ["capture", "check", "pawn", "castle", "knight", "queen", "forward", "centrality"]


def key(initial, prefix):
    return hashlib.sha256(json.dumps([initial, prefix], separators=(",", ":")).encode()).hexdigest()


def move_style(board, uci):
    move = chess.Move.from_uci(uci)
    if move not in board.legal_moves:
        raise ValueError("Illegal persona candidate")
    piece = board.piece_type_at(move.from_square)
    forward = (chess.square_rank(move.to_square) - chess.square_rank(move.from_square)) / 7
    if not board.turn:
        forward *= -1
    center = (
        7
        - abs(chess.square_file(move.to_square) - 3.5)
        - abs(chess.square_rank(move.to_square) - 3.5)
    ) / 7
    return np.array(
        [
            board.is_capture(move),
            board.gives_check(move),
            piece == chess.PAWN,
            board.is_castling(move),
            piece == chess.KNIGHT,
            piece == chess.QUEEN,
            forward,
            center,
        ],
        dtype=float,
    )


def clean_games(records, cutoff):
    date.fromisoformat(cutoff)
    accepted, rejected = {}, Counter()
    for raw in records:
        try:
            date.fromisoformat(raw["date"])
            if raw["date"] >= cutoff:
                rejected["at_or_after_cutoff"] += 1
                continue
            if raw["headers"].get("Result") not in ["1-0", "0-1", "1/2-1/2"]:
                rejected["unfinished"] += 1
                continue
            if classify_control(raw["headers"].get("TimeControl", "")) != "classical":
                rejected["non_classical_or_unknown"] += 1
                continue
            if raw["fen"] != chess.STARTING_FEN or len(set(raw["players"])) != 2:
                rejected["invalid_start_or_identity"] += 1
                continue
            board = chess.Board(raw["fen"])
            for move in raw["moves"]:
                board.push_uci(move)
            identity = key(raw["fen"], [raw["date"], raw["players"], raw["moves"]])
            if identity in accepted:
                rejected["duplicate"] += 1
                continue
            accepted[identity] = dict(raw, id=identity)
        except (KeyError, ValueError, TypeError):
            rejected["invalid"] += 1
    return sorted(accepted.values(), key=lambda g: (g["date"], g["id"])), dict(rejected)


def build(records, players, cutoff):
    games, rejected = clean_games(records, cutoff)
    profiles, population = {}, {}
    for pid, info in players.items():
        profiles[pid] = dict(
            id=pid,
            name=info["name"],
            rating=info.get("rating"),
            games=[],
            openings={},
            positions={},
            style_sum=[0.0] * len(STYLE),
            style_n=0,
        )
    for game in games:
        board = chess.Board(game["fen"])
        url = source_url(game)
        prefix = []
        for ply, uci in enumerate(game["moves"]):
            pid = game["players"][0 if board.turn else 1]
            k = key(game["fen"], prefix)
            if ply <= 40:
                pop = population.setdefault(k, dict(n=0, moves={}))
                pop["n"] += 1
                pop["moves"][uci] = pop["moves"].get(uci, 0) + 1
            if pid in profiles:
                p = profiles[pid]
                if ply <= 40:
                    slot = p["positions"].setdefault(k, dict(n=0, moves={}))
                    slot["n"] += 1
                    slot["moves"][uci] = slot["moves"].get(uci, 0) + 1
                if ply >= 16:  # Descriptive non-book sample, not a latent personality label.
                    p["style_sum"] = (np.array(p["style_sum"]) + move_style(board, uci)).tolist()
                    p["style_n"] += 1
            prefix.append(uci)
            board.push_uci(uci)
        for side, pid in enumerate(game["players"]):
            if pid not in profiles:
                continue
            p = profiles[pid]
            color = "white" if side == 0 else "black"
            # Labels describe completed source games; never infer target-game continuation.
            opening = game["headers"].get("Opening") or game["headers"].get("ECO")
            if not opening:
                b = chess.Board(game["fen"])
                san = []
                for uci in game["moves"][:4]:
                    san.append(b.san(chess.Move.from_uci(uci)))
                    b.push_uci(uci)
                opening = " ".join(san) or "Unlabelled opening"
            label = color + ": " + opening
            op = p["openings"].setdefault(
                label, dict(name=opening, color=color, n=0, win=0, draw=0, loss=0, games=[])
            )
            outcome = result_for(game, pid)
            op["n"] += 1
            op[outcome] += 1
            op["games"].append(game["id"])
            p["games"].append(
                dict(
                    id=game["id"],
                    date=game["date"],
                    color=color,
                    opponent_id=game["players"][1 - side],
                    opponent=game["headers"].get(
                        "Black" if side == 0 else "White", game["players"][1 - side]
                    ),
                    event=game["headers"].get("Event", "Unknown event"),
                    opening=label,
                    result=outcome,
                    url=url,
                    plies=len(game["moves"]),
                )
            )
    for p in profiles.values():
        p["games"].sort(key=lambda g: (g["date"], g["id"]), reverse=True)
        p["style"] = dict(
            zip(STYLE, (np.array(p.pop("style_sum")) / max(1, p["style_n"])).tolist(), strict=False)
        )
        p["results"] = dict(Counter(g["result"] for g in p["games"]))
        p["recent_results"] = dict(Counter(g["result"] for g in p["games"][:20]))
    return dict(
        schema_version=1,
        cutoff=cutoff,
        profiles=profiles,
        population=population,
        coverage=dict(
            games=len(games),
            players_with_games=sum(bool(p["games"]) for p in profiles.values()),
            rejected=rejected,
            description="Available sourced classical games; incomplete career coverage.",
        ),
        style_features=STYLE,
        license="CC-BY-SA-4.0",
        source="https://database.lichess.org/#broadcasts",
    )


def context(artifact, initial, prefix, player, as_of):
    if artifact and artifact["cutoff"] > as_of:
        raise ValueError("Persona contains future games")
    k = key(initial, prefix)
    p = (artifact or {}).get("profiles", {}).get(player, {})
    own = p.get("positions", {}).get(k, dict(n=0, moves={}))
    pop = (artifact or {}).get("population", {}).get(k, dict(n=0, moves={}))
    return dict(
        familiarity_indexed=len(prefix) <= 40,
        player_id=player,
        prior_games=len(p.get("games", [])),
        personal=own,
        population=pop,
        style=[p.get("style", {}).get(f, 0.0) for f in STYLE],
        style_n=p.get("style_n", 0),
        cutoff=(artifact or {}).get("cutoff"),
        source=(artifact or {}).get("source"),
    )


def public_view(artifact):
    result = {k: v for k, v in artifact.items() if k not in ["profiles", "population"]}
    result["profiles"] = [
        {k: v for k, v in p.items() if k != "positions"}
        for p in artifact["profiles"].values()
        if p["games"]
    ]
    for p in result["profiles"]:
        p["games"] = [
            dict(
                g,
                opening_family=g["opening"].split(": ", 1)[0]
                + ": "
                + g["opening"].split(": ", 1)[-1].split(":", 1)[0],
            )
            for g in p["games"]
        ]
        families = {}
        for game in p["games"]:
            label = game["opening_family"]
            family = families.setdefault(
                label,
                dict(
                    name=label.split(": ", 1)[-1], color=game["color"], n=0, win=0, draw=0, loss=0
                ),
            )
            family["n"] += 1
            family[game["result"]] += 1
        p["opening_families"] = families
    result["model_inputs"] = [
        dict(
            name="Opening familiarity by colour and exact move order",
            status="used",
            scope="Experimental adaptive model",
        ),
        dict(
            name="Capture/check/piece/space tendencies",
            status="used",
            scope="Descriptive historical rates, not personality diagnoses",
        ),
        dict(
            name="Clock pressure now",
            status="used",
            scope="Predecision broadcast clock; explicit missing fallback",
        ),
        dict(
            name="Opponent and tournament history",
            status="descriptive",
            scope="Graph and commentary; not a trained opponent embedding",
        ),
        dict(
            name="Recent results and match situation",
            status="descriptive",
            scope="Sourced commentary; results alone do not establish form or confidence",
        ),
        dict(
            name="Recent decision quality adjusted for difficulty",
            status="not_available",
            scope="Needs dated engine annotations",
        ),
        dict(
            name="Think-time habits and reactions to surprises",
            status="not_available",
            scope="Needs audited clock coverage and held-out validation",
        ),
        dict(
            name="Preparation or psychological state",
            status="not_observable",
            scope="Familiarity is not proof of private preparation or intent",
        ),
    ]
    return result


def tendency_fact(artifact, player, board, uci):
    """A descriptive historical rate, never a claim of a player's intention."""
    p = artifact["profiles"].get(player, {})
    if board.fullmove_number <= 8 or not p.get("style_n"):
        return None
    move = chess.Move.from_uci(uci)
    if board.is_capture(move):
        category, noun = "capture", "captures"
    elif board.gives_check(move):
        category, noun = "check", "checks"
    else:
        category = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.QUEEN: "queen"}.get(
            board.piece_type_at(move.from_square)
        )
        noun = {"pawn": "pawn moves", "knight": "knight moves", "queen": "queen moves"}.get(
            category
        )
    if not category:
        return None
    text = f"{p['name']} chose {noun} in {p['style'][category] * 100:.1f}% of {p['style_n']} recorded non-opening decisions; {board.san(move)} is one of those move types."
    return dict(
        id="observed_tendency",
        text=text,
        source="player_history",
        inference=False,
        sources=[
            dict(
                url="https://github.com/akmenon1996/garry-chess-dpo/releases/download/adaptive-lab-2026-11-30/personas.json",
                date=artifact["cutoff"],
            )
        ],
    )

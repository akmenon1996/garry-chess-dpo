"""Experimental move reranking from clocks, standings and prior opponent choices."""

import hashlib
import io
import json
from collections import Counter
from math import isfinite
from pathlib import Path

import chess.engine
import chess.pgn
import numpy as np

from .timecontrol import moves_to_control

CONTEXT_MODEL = "dsc-context"


def prior_game(pgn):
    game = chess.pgn.read_game(io.StringIO(pgn))
    if (
        game is None or game.errors or game.board().fen() != chess.STARTING_FEN
        or game.headers.get("Result") not in {"1-0", "0-1", "1/2-1/2"}
    ):
        raise ValueError("Expected a completed standard game")
    return dict(
        round=int(game.headers["Round"].split(".")[0]),
        players=[game.headers["WhiteFideId"], game.headers["BlackFideId"]],
        result=game.headers["Result"],
        moves=[move.uci() for move in game.mainline_moves()],
    )


def signature(game):
    return hashlib.sha256(json.dumps(game, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_prior_games(root, sources, players, round_number):
    games = []
    for source in sources:
        try:
            game = prior_game((Path(root) / f'head-to-head-{source["round"]}.pgn').read_text())
            if (
                game["round"] != source["round"] or game["round"] >= round_number
                or set(game["players"]) != set(players) or signature(game) != source["sha256"]
            ):
                continue
            games.append(game)
        except (OSError, ValueError, KeyError):
            continue
    return games


def matchup_counts(games, board, prefix, player, opponent):
    """Count next choices at the identical move order by the same player and color."""
    counts = Counter()
    if board.root().fen() != chess.STARTING_FEN:
        return counts
    expected = [player, opponent] if board.turn else [opponent, player]
    for game in games:
        moves = game["moves"]
        if game["players"] == expected and len(moves) > len(prefix) and moves[:len(prefix)] == prefix:
            counts[moves[len(prefix)]] += 1
    return counts


def pressure_rerank(base, candidates, board, own_clock, opponent_clock, control, margin,
                    rounds_remaining, matchup, *, use_clock=True, use_match=True,
                    use_head_to_head=True):
    """Apply bounded hypotheses that can be scored against the tactical baseline."""
    own_clock = valid_clock(own_clock)
    opponent_clock = valid_clock(opponent_clock)
    remaining = moves_to_control(control, board.fullmove_number)
    clock_pressure = 0.0
    if own_clock is not None:
        pace = own_clock / (remaining or 1)
        relative = max(0, opponent_clock - own_clock) / max(opponent_clock, 1) if opponent_clock is not None else 0
        clock_pressure = max(0, 1 - pace / (30 if remaining else 300)) * (0.75 + 0.25 * relative)
    temperature = 1 + 0.20 * clock_pressure if use_clock else 1.0

    # A lead raises relative draw preference, while a deficit lowers it.
    # Model WDL is used as a move attribute, not as a calibrated game forecast.
    match_pressure = float(np.clip(margin / rounds_remaining, -1, 1))
    adjusted = np.power(np.asarray(base, dtype=float), 1 / temperature)
    if use_match and match_pressure:
        ply = board.ply()
        draw = np.array([
            chess.engine.Cp(c["cp"]).wdl(model="sf16", ply=ply).draws / 1000
            for c in candidates
        ])
        adjusted *= np.exp(0.5 * match_pressure * draw)
    adjusted /= adjusted.sum()

    counts = np.array([matchup.get(c["move"], 0) for c in candidates])
    repeats = int(counts.sum())
    if use_head_to_head and repeats:
        adjusted = (12 * adjusted + counts) / (12 + repeats)
    return adjusted, dict(
        own_clock_seconds=own_clock,
        opponent_clock_seconds=opponent_clock,
        moves_to_control=remaining,
        clock_pressure=clock_pressure,
        clock_temperature=temperature,
        score_margin=margin,
        rounds_remaining=rounds_remaining,
        match_draw_bias=0.5 * match_pressure if use_match else 0,
        head_to_head_hits=repeats,
        head_to_head_weight=repeats / (12 + repeats) if use_head_to_head else 0,
    )


def valid_clock(clock):
    return clock if clock is not None and isfinite(clock) and clock >= 0 else None

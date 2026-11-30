"""Engine/human move blending and pregame standings context."""

from datetime import datetime
from math import isfinite

import numpy as np

FIXED_BLEND = "dsc-stockfish-50"
TACTICAL_RERANKER = "dsc-tactical"


def blend(human, engine, engine_weight=0.5):
    """Mix two probability distributions in the same legal-move order."""
    return (1 - engine_weight) * np.asarray(human) + engine_weight * np.asarray(engine)


def evaluation_loss(cp):
    """Return the mover's score loss for each legal move, in pawns."""
    cp = np.asarray(cp, dtype=float)
    return np.clip(cp.max() - cp, 0, 2000) / 100


def tactical_rerank(human, loss, weight):
    """Reduce a move's human-policy weight in proportion to engine score loss."""
    human = np.asarray(human, dtype=float)
    adjusted = np.maximum(human, 1e-15) * np.exp(-weight * np.asarray(loss))
    return adjusted / adjusted.sum()


def pressure_context(standings, player, scheduled_start):
    """Build the mover's context from a dated standings snapshot."""
    scores = standings["scores"]
    remaining = standings["rounds_remaining"]
    timestamp = datetime.fromisoformat(standings["as_of"])
    start = datetime.fromisoformat(scheduled_start)
    if (
        standings["kind"] not in {"match", "table"}
        or player not in scores
        or len(scores) < 2
        or (standings["kind"] == "match" and len(scores) != 2)
        or any(not isfinite(value) or value < 0 for value in scores.values())
        or type(remaining) is not int
        or remaining < 1
        or timestamp.tzinfo is None
        or start.tzinfo is None
        or timestamp >= start
    ):
        raise ValueError("Invalid pregame standings")
    other_best = max(value for pid, value in scores.items() if pid != player)
    return dict(
        kind=standings["kind"],
        score=scores[player],
        best_other_score=other_best,
        score_margin=scores[player] - other_best,
        rounds_remaining=remaining,
        as_of=standings["as_of"],
        source=standings["source"],
    )

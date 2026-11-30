"""Historical form from completed prior-date games, not the evaluation sample."""

from collections import defaultdict
from math import isfinite


def rating(value):
    try:
        result = float(value)
        return result if isfinite(result) and 100 <= result <= 4000 else None
    except (TypeError, ValueError):
        return None


def prior_form(games, decay=0.95):
    """Map (date, player) to decayed score-minus-Elo-expectation and game count.

    Uses every complete game available in the corpus before this date; postpones
    same-day updates. It measures result form, not confidence or causality.
    """
    state = defaultdict(lambda: [0.0, 0.0, 0])
    batches = defaultdict(list)
    for game in games:
        batches[game["date"]].append(game)
    snapshots = {}
    for date, batch in sorted(batches.items()):
        for game in batch:
            for player in game["players"]:
                total, weight, n = state[player]
                snapshots[(date, player)] = dict(
                    residual=total / weight if weight else 0.0, games=n
                )
        for game in batch:
            h = game["headers"]
            score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(h.get("Result"))
            white, black = rating(h.get("WhiteElo")), rating(h.get("BlackElo"))
            if score is None or white is None or black is None:
                continue
            expected = 1 / (1 + 10 ** ((black - white) / 400))
            for side, player in enumerate(game["players"]):
                if not player:
                    continue
                residual = (score - expected) * (1 if side == 0 else -1)
                total, weight, n = state[player]
                state[player] = [decay * total + residual, decay * weight + 1, n + 1]
    return snapshots

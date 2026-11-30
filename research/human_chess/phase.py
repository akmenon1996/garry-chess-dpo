"""Explicit heuristic prior, calibrated only through separate held-out fitting."""

from math import isfinite


def phase_context(ply: int, familiarity_n: int, own_clock=None, opponent_clock=None) -> dict:
    if isinstance(ply, bool) or not isinstance(ply, int):
        raise TypeError("ply must be an integer")
    if ply < 0:
        raise ValueError("ply cannot be negative")

    if isinstance(familiarity_n, bool) or not isinstance(familiarity_n, int):
        raise TypeError("familiarity_n must be an integer")
    if familiarity_n < 0:
        raise ValueError("familiarity_n cannot be negative")

    if own_clock is not None:
        if isinstance(own_clock, bool) or not isinstance(own_clock, int | float):
            raise TypeError("own_clock must be a number or None")
        if not isfinite(own_clock) or own_clock < 0:
            raise ValueError("own_clock must be a non-negative finite number")

    if opponent_clock is not None:
        if isinstance(opponent_clock, bool) or not isinstance(opponent_clock, int | float):
            raise TypeError("opponent_clock must be a number or None")
        if not isfinite(opponent_clock) or opponent_clock < 0:
            raise ValueError("opponent_clock must be a non-negative finite number")

    opening_progress = max(0, 1 - ply / 32)
    familiarity = familiarity_n / (familiarity_n + 8)

    engine_prior = 0.1 + 0.5 * opening_progress * (0.4 + 0.6 * familiarity)
    human_prior = 1 - engine_prior

    time_pressure = 0 if own_clock is None else 1 / (1 + own_clock / 300)
    clock_known = own_clock is not None

    caveat = "Heuristic phase prior; familiarity is observed repertoire coverage, not proof of preparation."

    return {
        "opening_progress": opening_progress,
        "familiarity": familiarity,
        "engine_prior": engine_prior,
        "human_prior": human_prior,
        "time_pressure": time_pressure,
        "clock_known": clock_known,
        "caveat": caveat,
    }

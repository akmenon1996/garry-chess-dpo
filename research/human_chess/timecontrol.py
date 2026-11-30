"""Conservative PGN time-control parsing and approximate format classification."""

import re


def parse_control(text):
    if not isinstance(text, str):
        return None
    parts = text.strip().split(":")
    if not 1 <= len(parts) <= 3:
        return None
    stages = []
    for i, part in enumerate(parts):
        match = re.fullmatch(r"(?:(\d+)/)?(\d+)(?:\+(\d+))?", part)
        if not match:
            return None
        m, seconds, increment = match.groups()
        moves = int(m) if m else None
        seconds = int(seconds)
        if (
            (seconds < 1 and (i == 0 or int(increment or 0) == 0))
            or moves == 0
            or (moves is None and i != len(parts) - 1)
        ):
            return None
        stages.append(dict(moves=moves, seconds=seconds, increment=int(increment or 0)))
    return stages


def initial_clock(control):
    stages = parse_control(control)
    return float(stages[0]["seconds"]) if stages else None


def classify_control(control):
    stages = parse_control(control)
    if not stages:
        return "unknown"
    first = stages[0]
    estimate = (
        first["seconds"] * (40 / first["moves"] if first["moves"] else 1) + 40 * first["increment"]
    )
    return (
        "bullet"
        if estimate < 180
        else "blitz"
        if estimate < 600
        else "rapid"
        if estimate < 3600
        else "classical"
    )


def moves_to_control(control, fullmove):
    if fullmove < 1:
        raise ValueError("fullmove must be positive")
    boundary = 0
    for stage in parse_control(control) or []:
        if stage["moves"] is None:
            return None
        boundary += stage["moves"]
        if fullmove <= boundary:
            return boundary - fullmove + 1
    return None

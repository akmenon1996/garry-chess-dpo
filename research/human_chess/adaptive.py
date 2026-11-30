"""Experimental phase-aware engine mixture and regularized personal human residual."""

import math

import numpy as np

from .model import softmax
from .persona import move_style
from .phase import phase_context

GATE_NAMES = ["intercept", "early", "familiarity", "pressure", "engine_margin", "disagreement"]
FEATURE_NAMES = [
    "repertoire_log_ratio",
    *[
        "style_" + x
        for x in ["capture", "check", "pawn", "castle", "knight", "queen", "forward", "centrality"]
    ],
    "capture_x_pressure",
    "check_x_pressure",
]


def prepare(board, moves, human, candidates, persona, own_clock=None, opponent_clock=None):
    h = np.asarray(human, dtype=float)
    if (
        len(set(moves)) != len(moves)
        or h.shape != (len(moves),)
        or not np.isfinite(h).all()
        or np.any(h < 0)
        or abs(h.sum() - 1) > 1e-5
        or set(moves) != {m.uci() for m in board.legal_moves}
    ):
        raise ValueError("Adaptive model requires full legal probability support")
    h = np.maximum(h, 1e-15)
    h /= h.sum()
    cp = {c["move"]: c["cp"] for c in candidates}
    if set(cp) != set(moves) or not all(math.isfinite(v) for v in cp.values()):
        raise ValueError("Incomplete or nonfinite engine evidence")
    best = max(cp.values())
    loss = np.array([min(2000, max(0, best - cp[m])) for m in moves])
    own = persona["personal"]
    pop = persona["population"]
    phase = phase_context(len(board.move_stack), pop["n"], own_clock, opponent_clock)
    repertoire = np.array(
        [(own["moves"].get(m, 0) + 8 * h[i]) / (own["n"] + 8) for i, m in enumerate(moves)]
    )
    style = np.array([move_style(board, m) for m in moves])
    prior_style = np.array(persona["style"]) * min(1, persona["style_n"] / 100)
    x = np.column_stack(
        [
            np.clip(np.log(repertoire / h), -6, 6),
            style * prior_style,
            style[:, 0] * phase["time_pressure"],
            style[:, 1] * phase["time_pressure"],
        ]
    )
    margin = sorted(cp.values(), reverse=True)
    gate = np.array(
        [
            1.0,
            phase["opening_progress"],
            phase["familiarity"],
            phase["time_pressure"],
            min(1.0, (margin[0] - margin[1]) / 200) if len(margin) > 1 else 1.0,
            float(moves[int(np.argmax(h))] != max(moves, key=cp.get)),
        ]
    )
    return dict(human=h, loss=loss, x=x, gate=gate, phase=phase, persona=persona)


def predict(prepared, model, player=None, mode="adaptive"):
    x = prepared["x"]
    h = prepared["human"]
    weights = np.array(model["weights"])
    personal = np.array(model.get("profiles", {}).get(player, [0.0] * len(weights)))
    q = softmax((np.log(h) + x @ (weights + personal)) / model.get("temperature", 1.0))
    e = softmax(-prepared["loss"] / model["engine_temperature"])
    prior = prepared["phase"]["engine_prior"]
    logit = math.log(prior / (1 - prior)) + prepared["gate"] @ np.array(model["gate"])
    alpha = float(1 / (1 + np.exp(-np.clip(logit, -8, 8))))
    p = alpha * e + (1 - alpha) * q if mode == "adaptive" else q
    return p, dict(
        engine_weight=alpha,
        human_weight=1 - alpha,
        prior_engine_weight=prior,
        phase=prepared["phase"],
        prior_player_games=prepared["persona"]["prior_games"],
        familiar_position_games=prepared["persona"]["population"]["n"]
        if prepared["persona"].get("familiarity_indexed", True)
        else None,
        personal_position_games=prepared["persona"]["personal"]["n"]
        if prepared["persona"].get("familiarity_indexed", True)
        else None,
        context_cutoff=prepared["persona"]["cutoff"],
        feature_names=FEATURE_NAMES,
        player_residual=bool(np.any(personal)),
        status="experimental",
        model_id=model.get("id"),
        trained_until=model.get("trained_until"),
    )


def fit(rows, engine_temperature=150.0, personal=True, epochs=35, penalty=1.0, seed=42):
    counts = {}
    for r in rows:
        counts.setdefault(r["player"], set()).add(r["game_id"])
    model = dict(
        schema_version=1,
        weights=[0.0] * len(FEATURE_NAMES),
        gate=[0.0] * len(GATE_NAMES),
        profiles={
            p: [0.0] * len(FEATURE_NAMES) for p, g in counts.items() if personal and len(g) >= 3
        },
        temperature=1.0,
        engine_temperature=engine_temperature,
        feature_names=FEATURE_NAMES,
        gate_names=GATE_NAMES,
        penalty=penalty,
        trained_until=max(r["date"] for r in rows),
        status="experimental",
    )
    w = np.array(model["weights"])
    g = np.array(model["gate"])
    profiles = {p: np.array(v) for p, v in model["profiles"].items()}
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        for idx in rng.permutation(len(rows)):
            row = rows[idx]
            d = row["prepared"]
            y = row["target_index"]
            v = profiles.get(row["player"])
            q = softmax(np.log(d["human"]) + d["x"] @ (w + (v if v is not None else 0)))
            e = softmax(-d["loss"] / engine_temperature)
            prior = d["phase"]["engine_prior"]
            z = math.log(prior / (1 - prior)) + d["gate"] @ g
            a = 1 / (1 + np.exp(-np.clip(z, -8, 8)))
            py = max(1e-15, a * e[y] + (1 - a) * q[y])
            error = q.copy()
            error[y] -= 1
            gradient = d["x"].T @ error * ((1 - a) * q[y] / py)
            lr = 0.015 / (1 + epoch / 10)
            w -= lr * (np.clip(gradient, -5, 5) + 0.1 * w)
            g -= lr * (np.clip(-(e[y] - q[y]) / py * a * (1 - a) * d["gate"], -5, 5) + 0.1 * g)
            g[1] = max(0, g[1])  # Early-game prior cannot be trained into an inverted phase slope.
            if v is not None:
                v -= lr * (np.clip(gradient, -5, 5) + penalty * v)
    model.update(
        weights=w.tolist(), gate=g.tolist(), profiles={p: v.tolist() for p, v in profiles.items()}
    )
    return model

"""Explicit, predecision-only signal packet for the public research lab."""

import math

import chess
import numpy as np

from .experiment import features, outcome_vector, prior
from .features import FEATURES

OUTCOME_INPUTS = [
    "intercept",
    "tanh_white_eval_cp_over_400",
    "white_log_clock_difference_over_5",
    "white_rating_difference_over_400",
    "white_material_over_10",
    "white_signed_form_residual",
    "move_number_capped_100_over_100",
    "clock_missing",
]


def export_signals(row, models, forecasts, bundle):
    board = chess.Board(row["fen"])
    n = len(row["moves"])
    if len(row["x"]) != n or any(len(x) != len(FEATURES) for x in row["x"]):
        raise ValueError("Misaligned lab features")
    distributions = {}
    uncertainty = {}
    for model, values in forecasts.items():
        p = np.asarray(values, dtype=float)
        if p.shape != (n,) or not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum() - 1) > 1e-6:
            raise ValueError("Invalid lab distribution")
        distributions[model] = p.tolist()
        entropy = -float(sum(v * math.log2(v) for v in p if v > 0))
        uncertainty[model] = dict(
            entropy_bits=entropy,
            effective_choices=2**entropy,
            top1_mass=float(p.max()),
            top3_mass=float(np.sort(p)[-3:].sum()),
        )
    components = {}
    for name, model in models.items():
        mode = model["mode"]
        x = features(row, mode)
        base = -x[:, 0] if mode == "engine" else prior(row)
        shared = np.zeros(n)
        personal = np.zeros(n)
        profile = model.get("profiles", {}).get(row["player"])
        if mode not in ["engine", "human"]:
            shared = x @ np.asarray(model["weights"])
            if profile is not None:
                personal = x[:, 2:14] @ np.asarray(profile)
        components[name] = dict(
            mode=mode,
            temperature=model["temperature"],
            shared_weights=model["weights"],
            personal_weights=profile,
            prior=base.tolist(),
            shared=shared.tolist(),
            personal=personal.tolist(),
            logit=(base + shared + personal).tolist(),
        )
    candidates = []
    for rank, c in enumerate(row["candidates"], 1):
        candidates.append(
            dict(
                uci=c["move"],
                san=board.san(chess.Move.from_uci(c["move"])),
                rank=rank,
                cp_mover=c["cp"],
                cp_white=c["cp"] * (1 if board.turn else -1),
                loss_cp=row["candidates"][0]["cp"] - c["cp"],
                mate_mover=c.get("mate"),
                depth=c.get("depth"),
            )
        )
    clock = row.get("clock")
    return dict(
        schema_version=1,
        fen=board.fen(),
        initial_fen=row.get("initial_fen", board.fen()),
        known_prefix=row.get("known_prefix", []),
        side_to_move=row["turn"],
        moves=row["moves"],
        candidates=candidates,
        feature_names=FEATURES,
        feature_values=row["x"],
        probabilities=distributions,
        uncertainty=uncertainty,
        components=components,
        context=dict(
            player_id=row["player"],
            own_elo=row["own_elo"],
            opponent_elo=row["opponent_elo"],
            own_clock_seconds=clock,
            opponent_clock_seconds=row.get("opponent_clock"),
            clock_missing=clock is None,
            pressure_feature=0 if clock is None else 1 / (1 + max(clock, 0) / 60),
            prior_form=row.get("historical_form"),
            form_cutoff=bundle.get("cutoff"),
            profile_games=bundle.get("game_counts", {}).get(row["player"]),
            engine_nodes=bundle.get("nodes"),
            engine_sha256=bundle.get("engine_sha256"),
        ),
        outcome_inputs=dict(zip(OUTCOME_INPUTS, outcome_vector(row).tolist(), strict=True)),
        outcome_weights=bundle["outcome"]["weights"],
        outcome_temperature=bundle["outcome"]["temperature"],
        outcome_classes=bundle["outcome"]["classes"],
        caveats=[
            "DSC-150M is a neural policy; these hand-engineered features explain the older comparators, not DSC internals.",
            "Engine scores use a finite mate surrogate; mate distances are supplied separately.",
            "Missing clocks produce zero interaction features and remain explicitly marked missing.",
            "Comparator models share inputs and are not independent votes.",
        ],
        unavailable=[
            "Player-specific DSC attribution",
            "Opening familiarity/novelty reference",
            "Shallow/deep search stability",
            "Validated human difficulty score",
        ],
    )

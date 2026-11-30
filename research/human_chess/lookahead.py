"""Conditional model rollouts and bounded engine analysis, after primary commitment."""

import math

import chess
import chess.engine
import numpy as np


def beam_lines(
    board,
    prefix,
    policy,
    root_probabilities,
    white_elo,
    black_elo,
    initial_fen,
    depth=5,
    width=3,
    is_current=lambda: True,
):
    if not 1 <= depth <= 8 or not 1 <= width <= 3:
        raise ValueError("Lookahead budget out of range")
    beams = [(board.copy(), [], 0.0)]
    for step in range(depth):
        expanded = []
        for current, path, log_probability in beams:
            if not is_current():
                return None
            if current.is_game_over():
                expanded.append((current, path, log_probability))
                continue
            legal = sorted(m.uci() for m in current.legal_moves)
            if step == 0:
                p = np.asarray([root_probabilities[m] for m in legal])
            else:
                position = dict(
                    initial_fen=initial_fen,
                    prefix=prefix + [s["uci"] for s in path],
                    fen=current.fen(),
                    white_elo=white_elo,
                    black_elo=black_elo,
                    format="classical",
                )
                p = np.asarray(policy.probabilities(position, legal))
            if (
                p.shape != (len(legal),)
                or not np.isfinite(p).all()
                or np.any(p < 0)
                or abs(p.sum() - 1) > 1e-5
            ):
                raise ValueError("Invalid rollout probabilities")
            for index in np.argsort(-p, kind="stable")[:width]:
                probability = float(p[index])
                if probability <= 0:
                    continue
                move = chess.Move.from_uci(legal[index])
                joint_log = log_probability + math.log(probability)
                child_path = path + [
                    dict(
                        uci=move.uci(),
                        san=current.san(move),
                        probability=probability,
                        joint_probability=math.exp(joint_log),
                    )
                ]
                child = current.copy()
                child.push(move)
                child_path[-1]["fen"] = child.fen()
                expanded.append((child, child_path, joint_log))
        beams = sorted(expanded, key=lambda b: -b[2])[:width]
    return [
        dict(steps=path, probability=math.exp(logp), terminal=b.is_game_over())
        for b, path, logp in beams
    ]


def analyze(predictor, snapshot, forecast, is_current=lambda: True, include_engine=True):
    if predictor.challenger is None or not is_current():
        return None
    b = predictor.bundle
    board = chess.Board(snapshot["fen"])
    for move in snapshot["moves"]:
        board.push_uci(move)
    root = dict(zip(forecast["moves"], forecast["forecasts"][b["primary_model"]], strict=True))
    lines = beam_lines(
        board,
        snapshot["moves"],
        predictor.challenger,
        root,
        b["players"][b["expected_white"]]["rating"],
        b["players"][b["expected_black"]]["rating"],
        snapshot["fen"],
        is_current=is_current,
    )
    if lines is None or not is_current():
        return None
    if not include_engine:
        return dict(key=forecast['key'],ply=forecast['ply'],lines=lines,depth=5,beam_width=3)
    info = predictor.engine.analyse(
        board,
        chess.engine.Limit(nodes=1_000_000, time=1.0),
        multipv=min(3, board.legal_moves.count()),
        game=object(),
    )
    options = []
    primary = forecast["forecasts"][b["primary_model"]]
    human_order = np.argsort(-np.asarray(primary), kind="stable")
    human_ranks = {
        forecast["moves"][int(index)]: rank + 1 for rank, index in enumerate(human_order)
    }
    human_probs = dict(zip(forecast["moves"], primary, strict=True))
    for item in info:
        current = board.copy()
        pv = []
        for move in item["pv"][:8]:
            if move not in current.legal_moves:
                break
            item_step = dict(uci=move.uci(), san=current.san(move))
            current.push(move)
            item_step["fen"] = current.fen()
            pv.append(item_step)
        if pv:
            white_score = item["score"].pov(chess.WHITE)
            options.append(
                dict(
                    uci=pv[0]["uci"],
                    human_probability=float(human_probs[pv[0]["uci"]]),
                    human_rank=human_ranks[pv[0]["uci"]],
                    legal_move_count=len(forecast["moves"]),
                    human_model=b["primary_model"],
                    human_likelihood_caveat="Generic human-policy likelihood; not calibrated player-specific feasibility.",
                    san=pv[0]["san"],
                    pv=pv,
                    white_cp=white_score.score(),
                    white_mate=white_score.mate(),
                    depth=item.get("depth"),
                    nodes=item.get("nodes"),
                )
            )
    if not is_current():
        return None
    return dict(
        key=forecast["key"],
        ply=forecast["ply"],
        lines=lines,
        depth=5,
        beam_width=3,
        engine_options=options,
        engine_budget=dict(nodes=1_000_000, seconds=1.0),
        caveat="Conditional model likelihoods, not calibrated confidence; approximate beam search.",
    )

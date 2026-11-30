"""Evaluate frozen forecasts and fit a blend gate across chronological event splits."""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from .blend import blend, evaluation_loss, pressure_context, tactical_rerank
from .challenger_metrics import score, summarize
from .model import softmax


def prepare(row, engine_temperature):
    moves = row["moves"]
    human = np.asarray(row["human"], dtype=float)
    by_move = {c["move"]: c["cp"] for c in row["candidates"]}
    if set(moves) != set(by_move):
        raise ValueError("Engine and human legal moves differ")
    cp = np.asarray([by_move[move] for move in moves], dtype=float)
    loss = evaluation_loss(cp)
    engine = softmax(-loss / engine_temperature)
    score(moves, human, row["target"])
    human_best = sorted(human, reverse=True)
    engine_best = sorted(cp, reverse=True)
    clock = row.get("own_clock")
    features = [
        1.0,
        human_best[0] - (human_best[1] if len(moves) > 1 else 0),
        min((engine_best[0] - engine_best[1]) / 100, 3) if len(moves) > 1 else 0,
        0 if clock is None else 1 / (1 + max(clock, 0) / 300),
        float(clock is None),
        min(row["ply"] / 80, 1),
    ]
    return human, engine, features, loss


def fit(rows):
    """Regularized likelihood fit using only the training decisions."""
    x = np.asarray([r["features"] for r in rows])
    target_prob = np.asarray(
        [(r["human"][r["target_index"]], r["engine"][r["target_index"]]) for r in rows]
    )
    human, engine = target_prob.T
    weights = np.zeros(x.shape[1])
    for _ in range(400):
        alpha = gate(x, weights)
        p = np.maximum((1 - alpha) * human + alpha * engine, 1e-15)
        gradient = x.T @ ((human - engine) / p * alpha * (1 - alpha)) / len(x)
        weights -= 0.1 * (gradient + 0.02 * weights)
    return weights


def fit_tactical_weight(training):
    """Fit the bounded penalty on earlier decisions by log loss."""
    candidates = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8)
    def loss(weight):
        nll = 0.0
        for row in training:
            p = tactical_rerank(row["human"], row["loss"], weight)
            nll -= np.log(max(p[row["target_index"]], 1e-15))
        return nll
    return min(candidates, key=loss)


def gate(features, weights):
    return 1 / (1 + np.exp(-np.clip(np.asarray(features) @ weights, -8, 8)))


def report(rows, models):
    return {
        name: {
            phase: summarize(
                [
                    dict(game_id=r["game_id"], ply=r["ply"], **score(r["moves"], predict(r), r["target"]))
                    for r in selected
                ]
            )
            for phase, selected in [
                ("overall", rows),
                ("plies_0_to_19", [r for r in rows if r["ply"] < 20]),
                ("plies_20_to_39", [r for r in rows if 20 <= r["ply"] < 40]),
                ("plies_40_plus", [r for r in rows if r["ply"] >= 40]),
            ]
            if selected
        }
        for name, predict in models.items()
    }


def evaluate(corpus, events, standings=None, test_events=(), engine_temperature=0.5):
    if not np.isfinite(engine_temperature) or engine_temperature <= 0:
        raise ValueError("Engine temperature must be positive")
    standings = standings or {}
    rows = []
    game_events = set()
    for original in corpus:
        row = dict(original)
        date.fromisoformat(row["date"])
        row["event"] = events[row["game_id"]]
        game_events.add(row["event"])
        row["human"], row["engine"], row["features"], row["loss"] = prepare(row, engine_temperature)
        row["target_index"] = row["moves"].index(row["target"])
        if snapshot := standings.get(row["game_id"]):
            if date.fromisoformat(snapshot["scheduled_start"][:10]).isoformat() != row["date"]:
                raise ValueError("Standings schedule does not match the game date")
            row["pressure"] = pressure_context(snapshot, row["player"], snapshot["scheduled_start"])
        rows.append(row)
    models = {
        "dsc": lambda r: r["human"],
        "stockfish": lambda r: r["engine"],
        "fixed_50_50": lambda r: blend(r["human"], r["engine"]),
    }
    test_events = set(test_events)
    if not test_events:
        return dict(scope="retrospective", events=len(game_events), results=report(rows, models))
    if not test_events < game_events:
        raise ValueError("A held-out split needs known test events and distinct training events")
    test = [r for r in rows if r["event"] in test_events]
    train = [r for r in rows if r["event"] not in test_events]
    if max(r["date"] for r in train) >= min(r["date"] for r in test):
        raise ValueError("Training events must end before held-out events begin")
    weights = fit(train)
    tactical_weight = fit_tactical_weight(train)
    models["tactical_reranker"] = lambda row: tactical_rerank(row["human"], row["loss"], tactical_weight)
    models["position_gate"] = lambda r: blend(r["human"], r["engine"], gate(r["features"], weights))
    result = dict(scope="chronological_event_holdout", train_events=len(game_events - test_events),
                  test_events=len(test_events), tactical_weight=tactical_weight,
                  results=report(test, models), pressure={})
    for kind in ("match", "table"):
        training = [r for r in train if r.get("pressure", {}).get("kind") == kind]
        testing = [r for r in test if r.get("pressure", {}).get("kind") == kind]
        if any(len({r["pressure"]["score_margin"] for r in part}) < 2 for part in (training, testing)):
            result["pressure"][kind] = dict(status="insufficient_standings", train=len(training), test=len(testing))
            continue
        baseline_weights = fit(training)
        for row in training + testing:
            margin = np.clip(row["pressure"]["score_margin"] / row["pressure"]["rounds_remaining"], -2, 2)
            row["features"] = [*row["features"], margin, abs(margin)]
        pressure_weights = fit(training)
        result["pressure"][kind] = report(testing, {
            "without_standings": lambda r: blend(r["human"], r["engine"], gate(r["features"][:-2], baseline_weights)),
            "with_standings": lambda r: blend(r["human"], r["engine"], gate(r["features"], pressure_weights)),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="Adaptive study corpus JSON or JSONL")
    parser.add_argument("events", type=Path, help="JSON mapping game IDs to match or tournament IDs")
    parser.add_argument("--standings", type=Path, help="JSON mapping game IDs to dated pregame standings")
    parser.add_argument("--test-event", action="append", default=[])
    parser.add_argument("--engine-temperature", type=float, default=0.5)
    args = parser.parse_args()
    raw = args.corpus.read_text()
    corpus = json.loads(raw) if args.corpus.suffix == ".json" else [json.loads(line) for line in raw.splitlines()]
    events = json.loads(args.events.read_text())
    standings = json.loads(args.standings.read_text()) if args.standings else None
    result = evaluate(corpus, events, standings, args.test_event, args.engine_temperature)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

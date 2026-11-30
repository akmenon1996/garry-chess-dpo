"""Validation-selected chronological ablations, reproducible outputs and WDL baseline."""

import copy
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import chess
import numpy as np

from .data import digest
from .model import bootstrap_delta, softmax, summary

MODES = ("engine", "human", "hybrid", "personal", "clock", "form")


def features(row, mode):
    x = np.array(row["x"], dtype=float).copy()
    x[:, 14:] = 0
    if mode in ("clock", "form"):
        x[:, 14:17] = np.array(row["x"])[:, 14:17]
    if mode == "form":
        x[:, 17] = x[:, 0] * row.get("historical_form", {}).get("residual", 0.0)
    return x


def prior(row):
    p = np.array(row.get("human_probs", []), dtype=float)
    if len(p) != len(row["moves"]) or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("Every candidate needs a finite positive human probability")
    return np.log(p / p.sum())


def train(rows, mode, penalty=1.0, epochs=20, min_games=3, seed=42):
    counts = defaultdict(set)
    for r in rows:
        counts[r["player"]].add(r["game_id"])
    profiles = {p: np.zeros(12) for p, ids in counts.items() if len(ids) >= min_games}
    weights = np.zeros(18)
    if mode in ("engine", "human"):
        return dict(
            mode=mode, weights=weights.tolist(), profiles={}, temperature=1.0, penalty=penalty
        )
    rng = np.random.default_rng(seed)
    prepared = [(r, features(r, mode), prior(r)) for r in rows]
    personal = mode in ("personal", "clock", "form")
    for epoch in range(epochs):
        for idx in rng.permutation(len(prepared)):
            r, x, base = prepared[idx]
            profile = profiles.get(r["player"]) if personal else None
            logits = base + x @ weights
            if profile is not None:
                logits += x[:, 2:14] @ profile
            error = softmax(logits)
            error[r["moves"].index(r["target"])] -= 1
            lr = 0.004 / (1 + epoch / 10)
            weights -= lr * (np.clip(x.T @ error, -5, 5) + 0.1 * weights)
            if profile is not None:
                profile -= lr * (np.clip(x[:, 2:14].T @ error, -5, 5) + penalty * profile)
    return dict(
        mode=mode,
        weights=weights.tolist(),
        profiles={p: v.tolist() for p, v in profiles.items()} if personal else {},
        temperature=1.0,
        penalty=penalty,
        min_profile_games=min_games,
    )


def probabilities(row, model):
    mode = model["mode"]
    x = features(row, mode)
    logits = -x[:, 0] if mode == "engine" else prior(row)
    if mode not in ("engine", "human"):
        logits = logits + x @ np.array(model["weights"])
        profile = model["profiles"].get(row["player"])
        if profile is not None:
            logits += x[:, 2:14] @ np.array(profile)
    return softmax(logits / model["temperature"])


def score(rows, model):
    predictions = []
    for r in rows:
        p = probabilities(r, model)
        order = np.argsort(-p, kind="stable")
        target = r["moves"].index(r["target"])
        y = np.zeros(len(p))
        y[target] = 1
        predictions.append(
            dict(
                game_id=r["game_id"],
                player=r["player"],
                date=r["date"],
                ply=r["ply"],
                phase=r.get("phase", "unknown"),
                format=r.get("format", "unknown"),
                clock_band="missing"
                if r.get("clock") is None
                else "under_60s"
                if r["clock"] < 60
                else "over_60s",
                seen_player=r["player"] in model["profiles"],
                moves=r["moves"],
                target=r["target"],
                probabilities=p.tolist(),
                hit1=int(order[0] == target),
                hit3=int(target in order[:3]),
                nll=float(-np.log(max(p[target], 1e-15))),
                brier=float(((p - y) ** 2).sum()),
            )
        )
    return predictions


def metrics(predictions):
    result = summary(predictions)
    if not predictions:
        return result
    for dimension in ("player", "phase", "format", "clock_band", "seen_player"):
        groups = defaultdict(list)
        for p in predictions:
            groups[str(p[dimension])].append(p)
        result["by_" + dimension] = {k: summary(v) for k, v in sorted(groups.items())}
    result["player_macro_top1"] = float(np.mean([v["top1"] for v in result["by_player"].values()]))
    bins = []
    for i in range(10):
        bucket = [p for p in predictions if min(int(max(p["probabilities"]) * 10), 9) == i]
        if bucket:
            bins.append(
                dict(
                    lower=i / 10,
                    n=len(bucket),
                    confidence=float(np.mean([max(p["probabilities"]) for p in bucket])),
                    accuracy=float(np.mean([p["hit1"] for p in bucket])),
                )
            )
    result["calibration"] = bins
    result["ece"] = sum(b["n"] * abs(b["confidence"] - b["accuracy"]) for b in bins) / len(
        predictions
    )
    return result


def choose(train_rows, validation, mode, epochs, min_games):
    # The test set is never passed to model/temperature selection.
    best = None
    for penalty in (0.2, 1.0) if mode in ("personal", "clock", "form") else (1.0,):
        model = train(train_rows, mode, penalty, epochs, min_games)
        for temperature in (0.5, 0.75, 1.0, 1.5, 2.0):
            model["temperature"] = temperature
            nll = summary(score(validation, model))["nll"]
            if best is None or nll < best[0]:
                best = (nll, copy.deepcopy(model))
    best[1]["validation_nll"] = best[0]
    return best[1]


def outcome_vector(row):
    """Predecision white-perspective inputs; result is deliberately excluded."""
    sign = 1 if row.get("turn") == "white" else -1
    cp = max(c["cp"] for c in row["candidates"]) * sign
    clock = row.get("clock")
    other = row.get("opponent_clock")
    clock_diff = (
        0
        if clock is None or other is None
        else (np.log1p(max(clock, 0)) - np.log1p(max(other, 0))) * sign / 5
    )

    def elo(v):
        try:
            return float(v)
        except (ValueError, TypeError):
            return 2500.0

    b = chess.Board(row["fen"])
    material = sum(
        (1 if p.color else -1) * {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}[p.piece_type]
        for p in b.piece_map().values()
    )
    return np.array(
        [
            1,
            np.tanh(cp / 400),
            clock_diff,
            (elo(row.get("own_elo")) - elo(row.get("opponent_elo"))) * sign / 400,
            material / 10,
            row.get("historical_form", {}).get("residual", 0) * sign,
            min(b.fullmove_number, 100) / 100,
            float(clock is None or other is None),
        ]
    )


def outcome_model(train_rows, validation, test, epochs=100):
    labels = {"1-0": 0, "1/2-1/2": 1, "0-1": 2}
    x = np.array([outcome_vector(r) for r in train_rows])
    y = np.eye(3)[[labels[r["result"]] for r in train_rows]]
    counts = Counter(r["game_id"] for r in train_rows)
    weight = np.array([1 / counts[r["game_id"]] for r in train_rows])
    weight /= weight.sum()
    w = np.zeros((8, 3))
    for _ in range(epochs):
        logits = x @ w
        p = np.array([softmax(z) for z in logits])
        w -= 0.2 * (x.T @ ((p - y) * weight[:, None]) + 0.01 * w)

    def evaluate(rows, temp):
        preds = []
        for r in rows:
            p = softmax(outcome_vector(r) @ w / temp)
            target = labels[r["result"]]
            yy = np.eye(3)[target]
            preds.append(
                dict(
                    game_id=r["game_id"],
                    nll=float(-np.log(max(p[target], 1e-15))),
                    brier=float(((p - yy) ** 2).sum()),
                    probabilities=p.tolist(),
                )
            )
        return preds

    temp = min(
        (0.5, 0.75, 1, 1.5, 2), key=lambda t: np.mean([p["nll"] for p in evaluate(validation, t)])
    )
    predictions = evaluate(test, temp)
    return dict(
        classes=["white_win", "draw", "black_win"],
        weights=w.tolist(),
        temperature=temp,
        nll=float(np.mean([p["nll"] for p in predictions])),
        brier=float(np.mean([p["brier"] for p in predictions])),
        n=len(test),
        games=len({r["game_id"] for r in test}),
        caveat="Small outcome baseline; result labels are targets only. Not validated for betting or real-world probabilities.",
    ), predictions


def validate_folds(folds):
    intervals = []
    for fold in folds:
        boundaries = [fold[k] for k in ("train_before", "test_from", "test_before")]
        if not all(
            date.fromisoformat(a) < date.fromisoformat(b)
            for a, b in zip(boundaries, boundaries[1:])
        ):
            raise ValueError(
                "Require train_before < test_from < test_before (middle period is validation)"
            )
        for start, end in intervals:
            if max(start, boundaries[1]) < min(end, boundaries[2]):
                raise ValueError("Test windows must not overlap")
        intervals.append((boundaries[1], boundaries[2]))


def run_experiment(decisions, folds, out_dir, epochs=20, min_games=3):
    validate_folds(folds)
    rows = [json.loads(line) for line in open(decisions)]
    keys = [(r["game_id"], r["ply"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate decisions")
    for r in rows:
        prior(r)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    aggregate = defaultdict(list)
    for n, fold in enumerate(folds):
        train_rows = [r for r in rows if r["date"] < fold["train_before"]]
        val = [r for r in rows if fold["train_before"] <= r["date"] < fold["test_from"]]
        test = [r for r in rows if fold["test_from"] <= r["date"] < fold["test_before"]]
        if not train_rows or not val or not test:
            raise ValueError(f"Fold {n} needs nonempty train, validation and test")
        groups = [{r["game_id"] for r in part} for part in (train_rows, val, test)]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("A game occurs in multiple split periods")
        folder = out / f"fold-{n + 1}"
        folder.mkdir(exist_ok=True)
        report = dict(
            split=fold, train=len(train_rows), validation=len(val), test=len(test), models={}
        )
        artifacts = {}
        fold_preds = {}
        with (folder / "predictions.jsonl").open("w") as dest:
            for mode in MODES:
                model = choose(train_rows, val, mode, epochs, min_games)
                preds = score(test, model)
                fold_preds[mode] = preds
                aggregate[mode].extend(preds)
                report["models"][mode] = metrics(preds)
                artifacts[mode] = model
                for p in preds:
                    dest.write(json.dumps(dict(p, model=mode)) + "\n")
        report["personal_vs_hybrid_top1_ci"] = bootstrap_delta(
            fold_preds["hybrid"], fold_preds["personal"]
        )
        report["outcome"], wdl = outcome_model(train_rows, val, test)
        (folder / "outcome-predictions.json").write_text(json.dumps(wdl))
        (folder / "models.json").write_text(json.dumps(artifacts))
        (folder / "report.json").write_text(json.dumps(report, indent=2))
        reports.append(report)
    report = dict(
        decisions_sha256=digest(decisions),
        epochs=epochs,
        min_profile_games=min_games,
        folds=reports,
        aggregate={m: metrics(p) for m, p in aggregate.items()},
        personal_vs_hybrid_top1_ci=bootstrap_delta(aggregate["hybrid"], aggregate["personal"]),
        cautions=[
            "Retrospective cohort; corpus coverage incomplete.",
            "Sampled positions; report game-level uncertainty and player coverage.",
            "Maia-2 uses online Elo bins; elite FIDE ratings clamp to highest supported bin.",
            "Form is prior-game result residual, not causal confidence or full career history.",
            "Temperature and regularization selected on validation only; weights not refit on validation.",
        ],
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report

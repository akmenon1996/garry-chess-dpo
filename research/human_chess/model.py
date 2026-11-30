"""Regularized conditional-logit baseline, personal style offsets, frozen test weights."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import digest
from .features import FEATURES, STYLE


def softmax(logits):
    z = logits - np.max(logits)
    return np.exp(z) / np.exp(z).sum()


def matrix(row, mode):
    x = np.asarray(row["x"], dtype=float).copy()
    if mode in ("general", "personal"):
        x[:, 14:] = 0
    return x


def fit(rows, mode, epochs=30, seed=42):
    rng = np.random.default_rng(seed)
    w = np.zeros(len(FEATURES))
    w[0] = -1
    personal = defaultdict(lambda: np.zeros(12))
    for epoch in range(epochs):
        for i in rng.permutation(len(rows)):
            r = rows[i]
            x = matrix(r, mode)
            logits = x @ w
            if mode != "general":
                logits += x[:, STYLE] @ personal[r["player"]]
            error = softmax(logits)
            error[r["moves"].index(r["target"])] -= 1
            lr = 0.015 / (1 + epoch / 10)
            w -= lr * (np.clip(x.T @ error, -10, 10) + 0.05 * w)
            if mode != "general":
                personal[r["player"]] -= lr * (x[:, STYLE].T @ error + 0.5 * personal[r["player"]])
    return w, dict(personal)


def summary(predictions):
    if not predictions:
        return dict(n=0)
    return dict(
        n=len(predictions),
        games=len({r["game_id"] for r in predictions}),
        top1=float(np.mean([r["hit1"] for r in predictions])),
        top3=float(np.mean([r["hit3"] for r in predictions])),
        nll=float(np.mean([r["nll"] for r in predictions])),
        brier=float(np.mean([r["brier"] for r in predictions])),
    )


def bootstrap_delta(base, personal, seed=42, samples=1000):
    # Paired game-level resampling retains dependence among positions.
    games = defaultdict(list)
    for a, b in zip(base, personal):
        games[a["game_id"]].append(b["hit1"] - a["hit1"])
    if len(games) < 2:
        return None
    values = [np.array(v) for v in games.values()]
    rng = np.random.default_rng(seed)
    stats = [
        float(
            np.mean(
                np.concatenate([values[i] for i in rng.integers(len(values), size=len(values))])
            )
        )
        for _ in range(samples)
    ]
    return [float(x) for x in np.quantile(stats, [0.025, 0.975])]


def backtest(decisions, train_before, test_before, out_dir, epochs=30):
    rows = sorted(
        (json.loads(line) for line in open(decisions)),
        key=lambda r: (r["date"], r["game_id"], r["ply"]),
    )
    # Recent form uses only COMPLETED prior-date games. Same-day order is unknown.
    recent = defaultdict(lambda: (0.0, 0))
    by_date = defaultdict(list)
    for r in rows:
        by_date[r["date"]].append(r)
    for date, batch in sorted(by_date.items()):
        for r in batch:
            total, n = recent[r["player"]]
            form = total / max(n, 1) / 100
            x = np.asarray(r["x"])
            x[:, 17] = x[:, 0] * form
            r["x"] = x.tolist()
        for r in batch:
            chosen = r["moves"].index(r["target"])
            loss = r["x"][chosen][0] * 100
            total, n = recent[r["player"]]
            # Decayed observation history; sensitivity is a future experiment.
            recent[r["player"]] = (0.98 * total + loss, 0.98 * n + 1)
    train = [r for r in rows if r["date"] < train_before]
    test = [r for r in rows if train_before <= r["date"] < test_before]
    if not train or not test:
        raise ValueError("Both train and test need decisions; adjust dates or remove sample limits")
    if {r["game_id"] for r in train} & {r["game_id"] for r in test}:
        raise ValueError("Game crosses split")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results, all_predictions = {}, {}
    models = {}
    feature_path = Path(decisions).parent / "features.json"
    feature_config = json.loads(feature_path.read_text()) if feature_path.exists() else None
    for mode in ("engine", "general", "personal", "context"):
        w, offsets = (None, {}) if mode == "engine" else fit(train, mode, epochs)
        models[mode] = dict(
            weights=None if w is None else w.tolist(),
            offsets={k: v.tolist() for k, v in offsets.items()},
        )
        preds = []
        for r in test:
            x = matrix(r, mode)
            logits = -x[:, 0] if mode == "engine" else x @ w
            if mode in ("personal", "context") and r["player"] in offsets:
                logits += x[:, STYLE] @ offsets[r["player"]]
            p = softmax(logits)
            order = np.argsort(-p, kind="stable")
            y = r["moves"].index(r["target"])
            target = np.zeros(len(p))
            target[y] = 1
            preds.append(
                dict(
                    model=mode,
                    game_id=r["game_id"],
                    date=r["date"],
                    player=r["player"],
                    ply=r["ply"],
                    moves=r["moves"],
                    probabilities=p.tolist(),
                    target=r["target"],
                    hit1=int(order[0] == y),
                    hit3=int(y in order[:3]),
                    nll=float(-np.log(max(p[y], 1e-15))),
                    brier=float(((p - target) ** 2).sum()),
                )
            )
        all_predictions[mode] = preds
        results[mode] = summary(preds)
        results[mode]["per_player"] = {
            pid: summary([p for p in preds if p["player"] == pid])
            for pid in sorted({p["player"] for p in preds})
        }
        results[mode]["calibration"] = []
        for low in np.arange(0, 1, 0.1):
            bucket = [
                p
                for p in preds
                if low <= max(p["probabilities"]) < low + 0.1 + (1e-12 if low > 0.89 else 0)
            ]
            if bucket:
                results[mode]["calibration"].append(
                    dict(
                        lower=float(low),
                        n=len(bucket),
                        confidence=float(np.mean([max(p["probabilities"]) for p in bucket])),
                        accuracy=float(np.mean([p["hit1"] for p in bucket])),
                    )
                )
    report = dict(
        train_decisions=len(train),
        test_decisions=len(test),
        train_before=train_before,
        test_before=test_before,
        epochs=epochs,
        seed=42,
        decisions_sha256=digest(decisions),
        models=results,
        personal_top1_delta_ci=bootstrap_delta(
            all_predictions["general"], all_predictions["personal"]
        ),
        limitations=[
            "Linear baseline; no Maia checkpoint loaded.",
            "Engine softmax probabilities are a heuristic baseline.",
            "Recent form uses selected decisions, not a complete performance history.",
            "Cohort may be retrospective; consult ingest manifest.",
            "No outcome model trained.",
        ],
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "model.json").write_text(
        json.dumps(
            dict(
                features=FEATURES, models=models, engine=feature_config, train_before=train_before
            ),
            indent=2,
        )
    )
    with (out / "predictions.jsonl").open("w") as f:
        for preds in all_predictions.values():
            for p in preds:
                f.write(json.dumps(p) + "\n")
    return report


def predict(model_path, fen, engine_path, player="", clock=None, nodes=10000):
    """Predict a new position using the frozen context model (no labels required)."""
    import chess
    import chess.engine

    from .features import vectors

    board = chess.Board(fen)
    if not board.is_valid() or board.is_game_over():
        raise ValueError("A valid, non-terminal position is required")
    artifact = json.loads(Path(model_path).read_text())
    engine_config = artifact.get("engine")
    if engine_config and (
        engine_config["binary_sha256"] != digest(engine_path) or engine_config["nodes"] != nodes
    ):
        raise ValueError("Use the same engine binary and node budget as training")
    if artifact["features"] != FEATURES:
        raise ValueError("Incompatible feature schema")
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        engine.configure({"Threads": 1, "Hash": 32})
        info = engine.analyse(
            board, chess.engine.Limit(nodes=nodes), multipv=board.legal_moves.count(), game=object()
        )
    candidates = [
        dict(move=i["pv"][0].uci(), cp=i["score"].pov(board.turn).score(mate_score=100000))
        for i in info
    ]
    candidates.sort(key=lambda c: (-c["cp"], c["move"]))
    if {c["move"] for c in candidates} != {m.uci() for m in board.legal_moves}:
        raise RuntimeError("Incomplete engine candidates")
    x = np.asarray(vectors(board, candidates, clock))
    model = artifact["models"]["context"]
    logits = x @ np.array(model["weights"])
    if player in model["offsets"]:
        logits += x[:, STYLE] @ np.array(model["offsets"][player])
    probabilities = softmax(logits)
    return dict(
        player=player,
        personalized=player in model["offsets"],
        recent_form="not supplied; zero fallback",
        predictions=sorted(
            [dict(c, probability=float(p)) for c, p in zip(candidates, probabilities)],
            key=lambda c: -c["probability"],
        ),
    )

"""Reproducible chronological fitting, repertoire ablations and public study results."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import chess
import chess.engine
import numpy as np

from . import adaptive, persona
from .challenger_metrics import paired_compare, score, summarize
from .challenger_policies import load_policy
from .data import digest
from .model import softmax
from .timecontrol import initial_clock


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, separators=(",", ":")) + "\n")


def prepare(config):
    source = json.loads(Path(config["input"]).read_text())
    games, _ = persona.clean_games(source["games"], config["until"])
    selected = [
        g
        for g in games
        if config["from"] <= g["date"] < config["until"]
        and all(
            str(g["headers"].get(k, "")).isdigit() and 1000 <= int(g["headers"][k]) <= 3300
            for k in ["WhiteElo", "BlackElo"]
        )
    ]
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    profiles = {}
    policy = load_policy(config["policy"], config["cache"], config.get("device", "cpu"))
    with chess.engine.SimpleEngine.popen_uci(config["engine"]) as engine:
        engine.configure({"Threads": 1, "Hash": 32})
        for game in selected:
            cutoff = game["date"]
            if cutoff not in profiles:
                profiles[cutoff] = persona.build(games, source["players"], cutoff)
            board = chess.Board(game["fen"])
            prefix = []
            clocks = [initial_clock(game["headers"].get("TimeControl", ""))] * 2
            rng = random.Random(game["id"])
            early = list(range(min(16, len(game["moves"]))))
            later = list(range(16, min(100, len(game["moves"]))))
            chosen = set(
                rng.sample(early, min(4, len(early))) + rng.sample(later, min(12, len(later)))
            )
            for ply, uci in enumerate(game["moves"]):
                side = 0 if board.turn else 1
                if ply in chosen:
                    pid = game["players"][side]
                    own = float(game["headers"]["WhiteElo" if side == 0 else "BlackElo"])
                    opp = float(game["headers"]["BlackElo" if side == 0 else "WhiteElo"])
                    info = engine.analyse(
                        board,
                        chess.engine.Limit(nodes=config.get("nodes", 100000)),
                        multipv=board.legal_moves.count(),
                        game=object(),
                    )
                    candidates = [
                        dict(
                            move=i["pv"][0].uci(),
                            cp=i["score"].pov(board.turn).score(mate_score=100000),
                            depth=i.get("depth"),
                        )
                        for i in info
                    ]
                    candidates.sort(key=lambda c: (-c["cp"], c["move"]))
                    moves = [c["move"] for c in candidates]
                    position = dict(
                        initial_fen=game["fen"],
                        prefix=list(prefix),
                        fen=board.fen(),
                        white_elo=own if side == 0 else opp,
                        black_elo=opp if side == 0 else own,
                        format="classical",
                    )
                    human = policy.probabilities(position, moves)
                    pc = persona.context(profiles[cutoff], game["fen"], prefix, pid, cutoff)
                    rows.append(
                        dict(
                            game_id=game["id"],
                            date=cutoff,
                            player=pid,
                            ply=ply,
                            phase="opening" if ply < 16 else "later",
                            moves=moves,
                            target=uci,
                            position=position,
                            candidates=candidates,
                            human=human,
                            persona=pc,
                            own_clock=clocks[side],
                            opponent_clock=clocks[1 - side],
                        )
                    )
                    if len(rows) % 80 == 0:
                        print(json.dumps(dict(prepared=len(rows))), flush=True)
                board.push_uci(uci)
                prefix.append(uci)
                clocks[side] = (game.get("clocks") or [None] * len(game["moves"]))[ply]
    corpus = out / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(r) + "\n" for r in rows))
    write(
        out / "manifest.json",
        dict(
            config=config,
            input_sha256=digest(config["input"]),
            corpus_sha256=digest(corpus),
            policy=policy.metadata,
            n=len(rows),
            games=len(selected),
            nodes=config.get("nodes", 100000),
        ),
    )
    return dict(n=len(rows), games=len(selected))


def load_rows(config):
    out = Path(config["out"])
    manifest = json.loads((out / "manifest.json").read_text())
    if (
        digest(out / "corpus.jsonl") != manifest["corpus_sha256"]
        or digest(config["input"]) != manifest["input_sha256"]
    ):
        raise ValueError("Study inputs changed")
    rows = [json.loads(x) for x in (out / "corpus.jsonl").read_text().splitlines()]
    for r in rows:
        board = chess.Board(r["position"]["initial_fen"])
        for u in r["position"]["prefix"]:
            board.push_uci(u)
        if board.fen() != r["position"]["fen"] or len(r["position"]["prefix"]) != r["ply"]:
            raise ValueError("Target continuation leaked into prefix")
        if r["persona"]["cutoff"] > r["date"]:
            raise ValueError("Future persona")
        r["prepared"] = adaptive.prepare(
            board,
            r["moves"],
            r["human"],
            r["candidates"],
            r["persona"],
            r["own_clock"],
            r["opponent_clock"],
        )
        r["target_index"] = r["moves"].index(r["target"])
    return rows, manifest


def records(rows, model, kind="adaptive"):
    result = []
    for r in rows:
        if kind == "dsc-150m":
            p = r["prepared"]["human"]
        elif kind == "global-mixture":
            p = (
                model["global_alpha"]
                * softmax(-r["prepared"]["loss"] / model["engine_temperature"])
                + (1 - model["global_alpha"]) * r["prepared"]["human"]
            )
        elif kind == "phase-prior":
            a = r["prepared"]["phase"]["engine_prior"]
            p = (
                a * softmax(-r["prepared"]["loss"] / model["engine_temperature"])
                + (1 - a) * r["prepared"]["human"]
            )
        else:
            p, _ = adaptive.predict(
                r["prepared"],
                model,
                r["player"],
                mode="adaptive" if kind == "adaptive-persona" else "human",
            )
        result.append(
            dict(
                game_id=r["game_id"],
                player=r["player"],
                date=r["date"],
                ply=r["ply"],
                phase=r["phase"],
                moves=r["moves"],
                target=r["target"],
                probabilities=p.tolist(),
                **score(r["moves"], p, r["target"]),
            )
        )
    return result


def train(config):
    rows, manifest = load_rows(config)
    train = [r for r in rows if r["date"] < config["validation_from"]]
    val = [r for r in rows if config["validation_from"] <= r["date"] < config["test_from"]]
    test = [r for r in rows if config["test_from"] <= r["date"] < config["until"]]
    if not all([train, val, test]):
        raise ValueError("Empty chronological split")
    if any(
        {r["game_id"] for r in a} & {r["game_id"] for r in b}
        for a, b in [(train, val), (train, test), (val, test)]
    ):
        raise ValueError("Overlapping split games")
    candidates = []
    for temp in [75.0, 150.0, 300.0]:
        for personal in [False, True]:
            model = adaptive.fit(train, engine_temperature=temp, personal=personal)
            value = summarize(records(val, model, "adaptive-persona"))["nll"]
            candidates.append((value, model))
    _, model = min(candidates, key=lambda item: item[0])
    # The global-mixture ablation gets its own validation-selected weight.
    global_trials = []
    for alpha in np.arange(0, 1.01, 0.1):
        candidate = dict(model, global_alpha=float(alpha))
        global_trials.append(
            (summarize(records(val, candidate, "global-mixture"))["nll"], float(alpha))
        )
    model["global_alpha"] = min(global_trials)[1]
    model["validated_until"] = max(r["date"] for r in val)
    model["cutoff"] = config["test_from"]
    model["source_corpus_sha256"] = manifest["corpus_sha256"]
    model["id"] = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()
    out = Path(config["out"])
    write(out / "adaptive-model.json", model)
    output = {
        name: records(test, model, name)
        for name in [
            "dsc-150m",
            "global-mixture",
            "phase-prior",
            "human-persona",
            "adaptive-persona",
        ]
    }
    for name, rs in output.items():
        (out / (name + "-test.jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rs))
    report = dict(
        schema_version=1,
        qualification="Chronological development test; not an untouched prospective result.",
        split={
            name: dict(
                n=len(rs),
                games=len({r["game_id"] for r in rs}),
                date_from=min(r["date"] for r in rs),
                date_to=max(r["date"] for r in rs),
            )
            for name, rs in [("train", train), ("validation", val), ("test", test)]
        },
        metrics={name: summarize(rs) for name, rs in output.items()},
        slices={
            name: {
                phase: summarize([r for r in rs if r["phase"] == phase])
                for phase in ["opening", "later"]
                if any(r["phase"] == phase for r in rs)
            }
            for name, rs in output.items()
        },
        comparison=paired_compare(output["dsc-150m"], output["adaptive-persona"]),
        model_id=model["id"],
        corpus_sha256=manifest["corpus_sha256"],
        promotion="Experimental comparator only; primary DSC-150M remains frozen.",
        caveats=[
            "Small classical subset; unknown time controls excluded.",
            "Existing corpus has been explored in earlier research; this is development evidence.",
            "Model selection uses validation only; test labels never fit weights or persona.",
            "Preparation is a familiarity proxy, not an observed mental state.",
        ],
    )
    write(out / "report.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("action", choices=["prepare", "train"])
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text())
    print(json.dumps(prepare(config) if args.action == "prepare" else train(config)))


if __name__ == "__main__":
    main()

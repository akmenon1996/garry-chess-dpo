import argparse
import json

from .data import cohort, download, normalize
from .features import extract
from .model import backtest, predict


def main():
    p = argparse.ArgumentParser(description="Reproducible personalized human-chess backtesting")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("download")
    s.add_argument("url")
    s.add_argument("destination")
    s.add_argument("--license", required=True)
    s = sub.add_parser("cohort")
    s.add_argument("xml_zip")
    s.add_argument("output")
    s.add_argument("--as-of", required=True)
    s.add_argument("--top", type=int, default=200)
    s = sub.add_parser("ingest")
    s.add_argument("pgn", nargs="+")
    s.add_argument("--cohort", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("features")
    s.add_argument("games")
    s.add_argument("--cohort", required=True)
    s.add_argument("--engine", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--nodes", type=int, default=10000)
    s.add_argument("--max-positions", type=int)
    s.add_argument("--min-ply", type=int, default=16)
    s.add_argument("--max-per-game", type=int)
    s.add_argument("--max-games-per-month", type=int)
    s = sub.add_parser("backtest")
    s.add_argument("decisions")
    s.add_argument("--train-before", required=True)
    s.add_argument("--test-before", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--epochs", type=int, default=30)
    s = sub.add_parser("predict")
    s.add_argument("--model", required=True)
    s.add_argument("--fen", required=True)
    s.add_argument("--engine", required=True)
    s.add_argument("--player", default="")
    s.add_argument("--clock", type=float)
    s.add_argument("--nodes", type=int, default=10000)
    s = sub.add_parser("run")
    s.add_argument("config")
    s = sub.add_parser("forecast")
    s.add_argument("run_dir")
    s.add_argument("--engine", required=True)
    s.add_argument("--as-of", required=True)
    group = s.add_mutually_exclusive_group(required=True)
    group.add_argument("--fen")
    group.add_argument("--pgn")
    s.add_argument("--ply", type=int)
    s.add_argument("--player", default="")
    s.add_argument("--clock", type=float)
    s.add_argument("--opponent-clock", type=float)
    s.add_argument("--own-elo", type=int, default=2000)
    s.add_argument("--opponent-elo", type=int, default=2000)
    s.add_argument(
        "--mode", choices=["engine", "human", "hybrid", "personal", "clock", "form"], default="form"
    )
    a = p.parse_args()
    if a.command == "forecast":
        from .forecast import forecast

        result = forecast(
            a.run_dir,
            a.engine,
            a.as_of,
            a.fen,
            a.pgn,
            a.ply,
            a.player,
            a.clock,
            a.opponent_clock,
            a.own_elo,
            a.opponent_elo,
            a.mode,
        )
    elif a.command == "run":
        from .pipeline import run

        result = run(a.config)
    elif a.command == "predict":
        result = predict(a.model, a.fen, a.engine, a.player, a.clock, a.nodes)
    elif a.command == "download":
        result = download(a.url, a.destination, a.license)
    elif a.command == "cohort":
        result = cohort(a.xml_zip, a.output, a.as_of, a.top)
    elif a.command == "ingest":
        result = normalize(a.pgn, a.cohort, a.out)
    elif a.command == "features":
        if a.nodes < 1 or (a.max_positions is not None and a.max_positions < 1):
            p.error("nodes and max-positions must be positive")
        result = extract(
            a.games,
            a.cohort,
            a.engine,
            a.out,
            a.nodes,
            a.max_positions,
            a.min_ply,
            a.max_per_game,
            a.max_games_per_month,
        )
    else:
        from datetime import date

        if date.fromisoformat(a.train_before) >= date.fromisoformat(a.test_before):
            p.error("test-before must be later than train-before")
        result = backtest(a.decisions, a.train_before, a.test_before, a.out, a.epochs)
        result = {k: v for k, v in result.items() if k != "models"} | {
            "models": {
                k: {s: t for s, t in v.items() if s not in ("per_player", "calibration")}
                for k, v in result["models"].items()
            }
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

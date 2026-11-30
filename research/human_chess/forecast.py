"""Load a frozen experiment and predict a position or a supplied PGN prefix."""

import json
from datetime import date
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

from .data import digest
from .experiment import outcome_vector, probabilities
from .features import vectors
from .model import softmax
from .policy import MaiaPolicy
from .timecontrol import initial_clock


def forecast(
    run_dir,
    engine_path,
    as_of,
    fen=None,
    pgn=None,
    ply=None,
    player="",
    clock=None,
    opponent_clock=None,
    own_elo=2000,
    opponent_elo=2000,
    mode="form",
):
    date.fromisoformat(as_of)
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run.json").read_text())
    config = manifest["config"]
    if digest(engine_path) != manifest["engine"]["binary_sha256"]:
        raise ValueError("Forecast engine differs from benchmark binary")
    fold = config["folds"][-1]
    if as_of < fold["test_from"]:
        raise ValueError("Requested date predates model validation cutoff")
    if bool(fen) == bool(pgn):
        raise ValueError("Supply exactly one of fen or pgn")
    if pgn:
        with open(pgn) as src:
            game = chess.pgn.read_game(src)
        if game is None or game.errors:
            raise ValueError("Invalid PGN")
        all_nodes = list(game.mainline())
        stop = len(all_nodes) if ply is None else ply
        if stop < 0 or stop > len(all_nodes):
            raise ValueError("Invalid PGN prefix length")
        board = game.board()
        raw_control = game.headers.get("TimeControl", "")
        control = config.get("time_control_overrides", {}).get(raw_control, raw_control)
        clocks = [initial_clock(control)] * 2
        for node in all_nodes[:stop]:
            side = 0 if board.turn else 1
            board.push(node.move)
            clocks[side] = node.clock()
        side = 0 if board.turn else 1
        if clock is None:
            clock = clocks[side]
        if opponent_clock is None:
            opponent_clock = clocks[1 - side]
    else:
        board = chess.Board(fen)
    if not board.is_valid() or board.is_game_over():
        raise ValueError("Valid nonterminal board required")
    engine_path = str(Path(engine_path).resolve())
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        engine.configure({"Threads": 1, "Hash": 32})
        info = engine.analyse(
            board,
            chess.engine.Limit(nodes=config["nodes"]),
            multipv=board.legal_moves.count(),
            game=object(),
        )
    candidates = [
        dict(move=i["pv"][0].uci(), cp=i["score"].pov(board.turn).score(mate_score=100000))
        for i in info
    ]
    candidates.sort(key=lambda c: (-c["cp"], c["move"]))
    if {c["move"] for c in candidates} != {m.uci() for m in board.legal_moves}:
        raise ValueError("Incomplete engine candidates")
    moves = [c["move"] for c in candidates]
    policy = MaiaPolicy(
        config["checkpoint_dir"], config.get("policy_kind", "rapid"), config.get("device", "cpu")
    )
    if policy.metadata["checkpoint_sha256"] != manifest["policy"]["policy"]["checkpoint_sha256"]:
        raise ValueError("Policy checkpoint differs from benchmark")
    row = dict(
        player=player,
        fen=board.fen(),
        moves=moves,
        candidates=candidates,
        x=vectors(board, candidates, clock),
        human_probs=policy.probabilities(board.fen(), moves, own_elo, opponent_elo),
        clock=clock,
        opponent_clock=opponent_clock,
        own_elo=own_elo,
        opponent_elo=opponent_elo,
        turn="white" if board.turn else "black",
        historical_form=dict(residual=0.0, games=0),
    )
    # Historical form is read only from corpus games preceding the forecast date.
    from .history import prior_form

    games = [json.loads(line) for line in (run_dir / "normalized/games.jsonl").open()]
    games = [g for g in games if g["date"] < as_of]
    query = dict(date=as_of, players=[player, ""], headers={}, id="query")
    row["historical_form"] = prior_form(games + [query]).get(
        (as_of, player), row["historical_form"]
    )
    folder = run_dir / "evaluation" / f"fold-{len(config['folds'])}"
    models = json.loads((folder / "models.json").read_text())
    model = models[mode]
    p = probabilities(row, model)
    outcome = json.loads((folder / "report.json").read_text())["outcome"]
    wdl = softmax(outcome_vector(row) @ np.array(outcome["weights"]) / outcome["temperature"])
    return dict(
        as_of=as_of,
        mode=mode,
        personalized=player in model["profiles"],
        historical_form=row["historical_form"],
        clock=clock,
        opponent_clock=opponent_clock,
        predictions=sorted(
            [dict(c, probability=float(v)) for c, v in zip(candidates, p)],
            key=lambda c: -c["probability"],
        ),
        outcome=dict(zip(outcome["classes"], wdl.tolist())),
        limitations=[
            "Outcome baseline needs further validation.",
            "FEN input cannot reconstruct repetition history; PGN input supplies only the requested prefix.",
            "Historical form uses available prior corpus games, not a complete career record.",
        ],
    )

import csv
import json
import os

import chess
import numpy as np
import pytest
from human_chess.data import normalize
from human_chess.features import initial_clock, vectors
from human_chess.model import backtest, softmax


def fixture(tmp_path):
    c = tmp_path / "cohort.csv"
    c.write_text(
        "fide_id,name,rating,rank,as_of\n1,White,2700,1,2026-01-01\n2,Black,2690,2,2026-01-01\n"
    )
    p = tmp_path / "sample.pgn"
    p.write_text(
        '[Event "Synthetic"]\n[Date "2026.01.02"]\n[White "White"]\n[Black "Black"]\n[WhiteFideId "1"]\n[BlackFideId "2"]\n[Result "1-0"]\n[TimeControl "60+1"]\n\n1. e4 {[%clk 0:00:30]} e5 {[%clk 0:00:20]} 2. Nf3 Nc6 1-0\n'
    )
    return c, p


def test_dedup_coverage(tmp_path):
    c, p = fixture(tmp_path)
    r = normalize([p, p], c, tmp_path / "out")
    assert r["counts"]["accepted"] == 1 and r["counts"]["duplicate"] == 1
    rows = list(csv.DictReader(open(tmp_path / "out/coverage.csv")))
    assert rows[0]["decisions"] == "2" and rows[0]["clock_decisions"] == "1"


def test_features():
    x = vectors(chess.Board(), [dict(move="e2e4", cp=30), dict(move="g1f3", cp=10)], 60)
    assert len(x[0]) == 18
    assert x[1][0] == pytest.approx(0.2)
    assert x[1][14] == pytest.approx(0.1)
    assert initial_clock("40/7200:3600+30") == 7200
    assert initial_clock("5400+30") == 5400
    assert sum(softmax(np.array([10000, 9999]))) == pytest.approx(1)


def test_future_labels_cannot_change_model(tmp_path):
    rows = [
        dict(
            date=d,
            game_id=d,
            player="1",
            ply=20,
            moves=["e2e4", "g1f3"],
            target="e2e4",
            x=vectors(chess.Board(), [dict(move="e2e4", cp=20), dict(move="g1f3", cp=0)], 60),
        )
        for d in ["2026-01-01", "2026-01-02", "2026-02-01", "2026-02-02"]
    ]
    p = tmp_path / "decisions.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = backtest(p, "2026-02-01", "2026-03-01", tmp_path / "first", 2)
    assert result["train_decisions"] == result["test_decisions"] == 2
    rows[-1]["target"] = "g1f3"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    backtest(p, "2026-02-01", "2026-03-01", tmp_path / "second", 2)
    assert (tmp_path / "first/model.json").read_text() == (
        tmp_path / "second/model.json"
    ).read_text()
    preds = [json.loads(s) for s in (tmp_path / "first/predictions.jsonl").read_text().splitlines()]
    assert all(sum(r["probabilities"]) == pytest.approx(1) for r in preds)


def test_empty_split(tmp_path):
    p = tmp_path / "empty"
    p.write_text("")
    with pytest.raises(ValueError, match="Both train and test"):
        backtest(p, "2026-01-01", "2026-02-01", tmp_path / "out")


@pytest.mark.skipif(not os.environ.get("STOCKFISH"), reason="Set STOCKFISH for engine integration")
def test_engine_clock_and_candidates(tmp_path):
    from human_chess.features import extract

    c, p = fixture(tmp_path)
    normalize([p], c, tmp_path / "games")
    extract(
        tmp_path / "games/games.jsonl",
        c,
        os.environ["STOCKFISH"],
        tmp_path / "features",
        nodes=10000,
        min_ply=0,
    )
    rows = [json.loads(s) for s in (tmp_path / "features/decisions.jsonl").read_text().splitlines()]
    assert [r["clock"] for r in rows[:3]] == [60, 60, 30]
    assert len(rows[0]["moves"]) == 20
    assert all(r["target"] in r["moves"] for r in rows)


@pytest.mark.skipif(not os.environ.get("STOCKFISH"), reason="Set STOCKFISH for engine integration")
def test_control_override_is_recorded(tmp_path):
    from human_chess.features import extract

    c, p = fixture(tmp_path)
    p.write_text(p.read_text().replace("60+1", "90+30"))
    normalize([p], c, tmp_path / "games")
    result = extract(
        tmp_path / "games/games.jsonl",
        c,
        os.environ["STOCKFISH"],
        tmp_path / "features",
        nodes=10000,
        min_ply=0,
        control_overrides={"90+30": "5400+30"},
    )
    rows = [json.loads(s) for s in (tmp_path / "features/decisions.jsonl").read_text().splitlines()]
    assert rows[0]["format"] == "classical"
    assert rows[0]["clock"] == 5400
    assert rows[0]["time_control"] == "5400+30"
    assert rows[0]["original_time_control"] == "90+30"
    assert result["control_overrides"] == {"90+30": "5400+30"}

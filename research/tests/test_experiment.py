import copy
import json

import chess
import numpy as np
import pytest
from human_chess.experiment import (
    outcome_vector,
    probabilities,
    run_experiment,
    train,
    validate_folds,
)
from human_chess.features import vectors
from human_chess.history import prior_form
from human_chess.policy import enrich_policy


def row(date, player="a", gid=None):
    return dict(
        game_id=gid or date,
        date=date,
        player=player,
        ply=20,
        moves=["e2e4", "g1f3"],
        target="e2e4",
        human_probs=[0.6, 0.4],
        x=vectors(chess.Board(), [dict(move="e2e4", cp=20), dict(move="g1f3", cp=0)], 60),
        fen=chess.STARTING_FEN,
        candidates=[dict(move="e2e4", cp=20), dict(move="g1f3", cp=0)],
        result="1-0",
        turn="white",
        historical_form=dict(residual=0.0, games=0),
    )


def test_format_and_future_labels_do_not_enter_outcome_inputs():
    a = row("2026-05-01")
    b = copy.deepcopy(a)
    b["result"] = "0-1"
    np.testing.assert_array_equal(outcome_vector(a), outcome_vector(b))


def test_sparse_player_backs_off():
    a = row("2026-05-01")
    model = train([a], "personal", epochs=2, min_games=3)
    assert model["profiles"] == {}
    b = copy.deepcopy(a)
    b["player"] = "unknown"
    np.testing.assert_array_equal(probabilities(a, model), probabilities(b, model))


def test_form_uses_all_prior_games_and_delays_same_day():
    def game(date, result, gid):
        return dict(
            id=gid,
            date=date,
            players=["a", "b"],
            headers=dict(Result=result, WhiteElo="2700", BlackElo="2700"),
        )

    games = [
        game("2026-05-01", "1-0", "1"),
        game("2026-05-01", "0-1", "2"),
        game("2026-05-02", "1-0", "3"),
    ]
    forms = prior_form(games)
    assert forms[("2026-05-01", "a")]["games"] == 0
    assert forms[("2026-05-02", "a")]["games"] == 2
    changed = copy.deepcopy(games)
    changed[-1]["headers"]["Result"] = "0-1"
    assert prior_form(changed) == forms


def test_fold_overlap_rejected():
    with pytest.raises(ValueError, match="overlap"):
        validate_folds(
            [
                dict(train_before="2026-05-01", test_from="2026-06-01", test_before="2026-08-01"),
                dict(train_before="2026-05-01", test_from="2026-07-01", test_before="2026-09-01"),
            ]
        )


def test_test_targets_cannot_change_selected_models(tmp_path):
    rows = [row(d) for d in ["2026-05-01", "2026-05-02", "2026-06-01", "2026-07-01", "2026-07-02"]]
    source = tmp_path / "rows.jsonl"

    def write():
        source.write_text("".join(json.dumps(r) + "\n" for r in rows))

    folds = [dict(train_before="2026-06-01", test_from="2026-07-01", test_before="2026-08-01")]
    write()
    report = run_experiment(source, folds, tmp_path / "a", epochs=2)
    rows[-1]["target"] = "g1f3"
    rows[-1]["result"] = "0-1"
    write()
    run_experiment(source, folds, tmp_path / "b", epochs=2)
    assert (tmp_path / "a/fold-1/models.json").read_bytes() == (
        tmp_path / "b/fold-1/models.json"
    ).read_bytes()
    assert report["aggregate"]["human"]["n"] == 2
    predictions = [
        json.loads(s) for s in (tmp_path / "a/fold-1/predictions.jsonl").read_text().splitlines()
    ]
    assert all(sum(r["probabilities"]) == pytest.approx(1) for r in predictions)
    assert report["aggregate"]["human"]["by_clock_band"]["missing"]["n"] == 2


def test_pretrained_overlap_rejected(tmp_path):
    class FakePolicy:
        metadata = {"training_end": "2023-11-30"}

        def probabilities(self, *args):
            raise AssertionError("Must reject before inference")

    p = tmp_path / "rows.jsonl"
    p.write_text(json.dumps(row("2023-10-01")) + "\n")
    with pytest.raises(ValueError, match="overlaps"):
        enrich_policy(p, tmp_path / "out.jsonl", FakePolicy())

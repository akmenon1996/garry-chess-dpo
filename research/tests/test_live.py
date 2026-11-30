import json

import chess
import pytest
from human_chess.live import Ledger, evaluate, pgn_frames, position_key, read_events, snapshot


def bundle():
    return dict(expected_white="1", expected_black="2", expected_round="6.1")


def game(moves="*"):
    return (
        '[Event "Test"]\n[WhiteFideId "1"]\n[BlackFideId "2"]\n[Round "6.1"]\n[Result "*"]\n\n'
        + moves
        + "\n\n"
    )


def test_stream_frames_keep_header_separator():
    frames = list(pgn_frames((game("*") + game("1. e4 *")).splitlines()))
    assert len(frames) == 2
    assert snapshot(frames[0], bundle())["moves"] == []
    assert snapshot(frames[1], bundle())["moves"] == ["e2e4"]
    with pytest.raises(ValueError, match="players"):
        snapshot(game().replace('[WhiteFideId "1"]', '[WhiteFideId "3"]'), bundle())


def test_ledger_hash_and_single_writer(tmp_path):
    p = tmp_path / "events.jsonl"
    ledger = Ledger(p)
    ledger.append("test", value=1)
    with pytest.raises(BlockingIOError):
        Ledger(p)
    ledger.close()
    assert read_events(p)[0]["value"] == 1
    text = p.read_text().replace('"value": 1', '"value": 2')
    p.write_text(text)
    with pytest.raises(ValueError, match="Corrupt"):
        read_events(p)


def events(completed=150, mode="live", jump=False):
    start = dict(
        kind="snapshot",
        seq=0,
        session="a",
        fen=chess.STARTING_FEN,
        moves=[],
        result="*",
        received_ns=100,
    )
    key = position_key(chess.STARTING_FEN, [])
    pred = dict(
        kind="prediction",
        seq=1,
        session="a",
        mode=mode,
        forecast=dict(key=key, moves=["e2e4", "d2d4"], forecasts={"engine": [0.8, 0.2]}),
    )
    commit = dict(
        kind="prediction_committed", seq=2, session="a", time_ns=completed, prediction_seq=1
    )
    obs = dict(
        kind="snapshot",
        seq=3,
        session="a",
        fen=chess.STARTING_FEN,
        moves=["e2e4", "e7e5"] if jump else ["e2e4"],
        result="*",
        received_ns=200,
    )
    return [start, pred, commit, obs]


def test_prediction_must_be_committed_before_receipt():
    r = evaluate(events())
    assert r["scored"] == 1 and r["models"]["engine"]["top1"] == 1
    r = evaluate(events(completed=201))
    assert r["scored"] == 0 and r["missed"] == 1
    a = events()
    a.pop(2)
    assert evaluate(a)["scored"] == 0


def test_replay_and_resume_gaps_cannot_claim_prospective():
    assert evaluate(events(mode="replay"))["scored"] == 0
    assert evaluate(events(mode="replay"), prediction_mode="replay")["scored"] == 1
    a = events()
    a[-1]["session"] = "restart"
    assert evaluate(a)["scored"] == 0


def test_batch_jump_and_already_existing_history():
    r = evaluate(events(jump=True))
    assert (r["observed"], r["scored"], r["missed"]) == (2, 1, 1)
    a = events(jump=True)
    a[0]["moves"] = ["e2e4"]
    assert evaluate(a)["observed"] == 1


def test_feed_correction_uses_final_line_without_backfill():
    a = events()
    a.append(dict(a[-1], seq=4, moves=["d2d4"], received_ns=300))
    r = evaluate(a)
    assert r["corrections"] == 1 and r["models"]["engine"]["top1"] == 0


def test_live_refuses_mixed_bundle_ledger_before_network(tmp_path):
    from human_chess.live import run_live

    root = tmp_path / "bundle"
    root.mkdir()
    (root / "bundle.json").write_text("{}")
    out = tmp_path / "out"
    ledger = Ledger(out / "events.jsonl")
    ledger.append("session_start", bundle_sha256="different")
    ledger.close()
    with pytest.raises(ValueError, match="different frozen bundle"):
        run_live(root, out, max_seconds=1)


def test_launcher_rejects_changed_fingerprint(tmp_path):
    from human_chess.launch import launch

    root = tmp_path / "bundle"
    root.mkdir()
    (root / "bundle.json").write_text("{}")
    with pytest.raises(ValueError, match="fingerprint"):
        launch(root, tmp_path / "out", "not-the-sha")


def test_form_refresh_reconciles_dates_without_changing_models(tmp_path):
    from human_chess.match import freeze_recent_form

    root = tmp_path / "bundle"
    root.mkdir()
    (root / "models.json").write_text('{"frozen":true}')
    (root / "bundle.json").write_text(
        json.dumps(dict(players={"1": {}, "2": {}}, cutoff="2026-11-30"))
    )
    schedule = tmp_path / "schedule.json"
    schedule.write_text(json.dumps(dict(rounds=[dict(name="Game 1", startsAt=1795528800000)])))
    pgn = tmp_path / "game.pgn"
    pgn.write_text(
        game("1. e4 e5 1-0")
        .replace('[Event "Test"]', '[Event "Test"]\n[WhiteElo "2700"]\n[BlackElo "2700"]')
        .replace('[Round "6.1"]', '[Round "1.1"]')
        .replace('[Result "*"]', '[Result "1-0"]')
    )
    history = tmp_path / "history.jsonl"
    history.write_text("")
    out = tmp_path / "final"
    freeze_recent_form(root, schedule, pgn, history, out, expected_games=1)
    result = json.loads((out / "bundle.json").read_text())
    assert result["prior_match_games"][0]["date"] == "2026-11-24"
    assert result["form"]["1"]["games"] == 1
    assert (out / "models.json").read_bytes() == (root / "models.json").read_bytes()


def test_outcome_diagnostics_wait_for_final_result():
    a = events()
    a[1]["forecast"]["outcome"] = {"white_win": 0.5, "draw": 0.4, "black_win": 0.1}
    assert evaluate(a)["outcome_diagnostics"] is None
    a[-1]["result"] = "1-0"
    result = evaluate(a)["outcome_diagnostics"]
    assert result["n"] == 1 and result["mean_brier"] == pytest.approx(0.42)


def test_retrospective_form_excludes_current_and_future_results(tmp_path):
    from human_chess.live import retrospective_form

    history = tmp_path / "history.jsonl"
    history.write_text("")

    def result(date, score, gid):
        return dict(
            id=gid,
            date=date,
            players=["1", "2"],
            headers=dict(Result=score, WhiteElo="2700", BlackElo="2700"),
        )

    b = dict(
        players={"1": {}, "2": {}},
        prior_match_games=[
            result("2026-11-26", "1/2-1/2", "3"),
            result("2026-11-28", "1-0", "4"),
            result("2026-11-29", "0-1", "5"),
        ],
    )
    a = retrospective_form(b, history, "2026-11-28")
    assert a["1"]["games"] == 1 and a["1"]["residual"] == 0
    b["prior_match_games"][1]["headers"]["Result"] = "0-1"
    assert retrospective_form(b, history, "2026-11-28") == a
    assert retrospective_form(b, history, "2026-11-29")["1"]["games"] == 2


@pytest.mark.parametrize(
    ("line_commit_ns", "session", "scores"),
    [(180, "a", (1, 1)), (200, "a", (0, 0)), (180, "b", (0, 0))],
)
def test_sequence_scores_use_commit_before_first_move(line_commit_ns, session, scores):
    start, prediction, commitment, observed = events()
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]
    packet = dict(
        kind="analysis", seq=3, session=session, prediction_seq=prediction["seq"],
        data=dict(lines=[
            dict(steps=[dict(uci=move) for move in ["e2e4", "e7e5", "f1c4", "b8c6", "g1f3"]]),
            dict(steps=[dict(uci=move) for move in moves]),
        ]),
    )
    marker = dict(kind="analysis_committed", seq=4, session=session, time_ns=line_commit_ns,
                  analysis_seq=packet["seq"])
    observed = dict(observed, seq=5)
    final = dict(observed, seq=6, moves=moves, received_ns=250)
    result = evaluate([start, prediction, commitment, packet, marker, observed, final])
    assert result["models"]["engine"]["top1"] == 1
    assert result["sequence_scores"]["2"] == dict(windows=4, scored=scores[0],
                                                  first=scores[0], any=scores[1])
    assert result["sequence_scores"]["3"] == dict(windows=3, scored=scores[0],
                                                  first=0, any=scores[1])
    assert result["sequence_scores"]["5"] == dict(windows=1, scored=scores[0],
                                                  first=0, any=scores[1])

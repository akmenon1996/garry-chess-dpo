import chess
import pytest
from human_chess.commentary import grounded
from human_chess.human_history import build, lookup, recent_window

PLAYERS = {"w": {"name": "Gukesh D"}, "b": {"name": "Sindarov, Javokhir"}}
BUNDLE = dict(expected_white="w", expected_black="b", cutoff="2026-11-30")


def game(date, white="w", black="b", moves=None, result="1/2-1/2", round="1.1", control="7200"):
    return dict(
        id=date + round,
        date=date,
        players=[white, black],
        fen=chess.STARTING_FEN,
        moves=moves or ["e2e4", "e7e5", "g1f3"],
        headers=dict(
            Result=result,
            Round=round,
            White=PLAYERS[white]["name"],
            Black=PLAYERS[black]["name"],
            TimeControl=control,
            GameURL="https://lichess.org/example/" + date + round,
        ),
        match=True,
    )


def test_personal_opening_counts_results_color_and_future_exclusion():
    a = game("2026-11-20", result="1-0")
    records = [
        a,
        dict(a),
        game("2026-11-21", moves=["d2d4", "d7d5"]),
        game("2026-11-22"),
        game("2026-11-23", white="b", black="w", result="1-0"),
        game("2026-11-30", result="1-0"),
        game("2026-11-24", result="*"),
        game("2026-11-19", control="300"),
    ]
    profile = build(records, PLAYERS, "2026-11-30")
    human = lookup(profile, dict(fen=chess.STARTING_FEN, moves=[]), BUNDLE)
    first = human["facts"]["e2e4"][0]
    assert "2 of 3" in first["text"] and "1 wins, 1 draws and 0 losses" in first["text"]
    assert human["sample"]["n"] == 3
    assert profile["coverage"]["accepted_games"] == 4
    assert profile["coverage"]["excluded"]["on_or_after_cutoff"] == 1
    assert profile["coverage"]["excluded"]["duplicate"] == 1


def test_match_deficit_and_loss_are_facts_but_intent_is_conditional():
    matches = [
        game("2026-11-24", round="1.1"),
        game("2026-11-25", round="2.1"),
        game("2026-11-26", round="3.1"),
        game("2026-11-28", round="4.1"),
        game("2026-11-29", white="b", black="w", result="1-0", round="5.1"),
    ]
    profile = build(matches, PLAYERS, "2026-11-30", match_games=matches)
    context = lookup(profile, dict(fen=chess.STARTING_FEN, moves=[]), BUNDLE)
    facts = {f["id"]: f for f in context["facts"]["e2e4"]}
    assert (
        "lost Game 5" in facts["match_situation"]["text"]
        and "2–3" in facts["match_situation"]["text"]
    )
    assert (
        facts["familiar_after_loss"]["inference"] and "may" in facts["familiar_after_loss"]["text"]
    )
    assert not facts["match_situation"]["inference"]
    summary = grounded(chess.Board(), {"dsc-150m": [{"uci": "e2e4"}]}, human_context=context)[
        "e2e4"
    ]
    assert summary["text"].startswith("Gukesh has opened with e4")
    assert "e2 to e4" not in summary["text"]


def test_midgame_move_order_denominator_is_not_all_games():
    records = [
        game("2026-11-20"),
        game("2026-11-21", moves=["e2e4", "c7c5", "g1f3"]),
        game("2026-11-22", moves=["d2d4", "d7d5", "c2c4"]),
    ]
    profile = build(records, PLAYERS, "2026-11-30")
    ctx = lookup(profile, dict(fen=chess.STARTING_FEN, moves=["e2e4", "e7e5"]), BUNDLE)
    text = ctx["facts"]["g1f3"][0]["text"]
    assert "1 of 1" in text and "move order" in text


def test_boundary_day_ties_are_kept_and_future_profile_rejected():
    chosen = recent_window(
        [
            dict(id="a", date="2026-11-20"),
            dict(id="b", date="2026-11-20"),
            dict(id="c", date="2026-11-21"),
        ],
        2,
    )
    assert len(chosen) == 3
    artifact = build([game("2026-11-20")], PLAYERS, "2026-12-01")
    with pytest.raises(ValueError, match="beyond"):
        lookup(artifact, dict(fen=chess.STARTING_FEN, moves=[]), BUNDLE)


def test_llm_selection_cannot_displace_the_personal_evidence(monkeypatch):
    from human_chess.commentary import context, generate

    matches = [
        game("2026-11-28", round="4.1"),
        game("2026-11-29", white="b", black="w", result="1-0", round="5.1"),
    ]
    history = build(matches, PLAYERS, "2026-11-30", match_games=matches)
    snapshot = dict(fen=chess.STARTING_FEN, moves=[])
    human = lookup(history, snapshot, BUNDLE)
    forecast = dict(
        ply=0, moves=["e2e4", "d2d4"], forecasts={"dsc-150m": [0.8, 0.2]}, human_context=human
    )
    packet, sha, explanations = context(
        chess.Board(), snapshot, forecast, dict(BUNDLE, primary_model="dsc-150m")
    )
    assert all("sources" not in f for facts in packet["evidence"].values() for f in facts)
    monkeypatch.setattr(
        "human_chess.commentary.select_evidence",
        lambda *a: ({"e2e4": ["match_situation"], "d2d4": ["match_situation"]}, {}),
    )
    output = generate(packet, sha, explanations, "unused")
    selected = output["explanations"]["e2e4"]
    assert selected["text"].startswith("Gukesh has opened with e4")
    assert "may lean" in selected["text"] and "lost Game 5" in selected["text"]
    assert "e2 to e4" not in selected["text"]

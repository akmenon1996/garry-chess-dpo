import chess.pgn
import io
import pytest

from human_chess.backfill import compare_source, replay


def test_replay_runs_only_on_gaps_and_sees_only_pre_move_clocks():
    pgn = ('[Result "1/2-1/2"]\n[ECO "C20"]\n\n'
           '1. e4 {[%clk 1:59:55]} e5 {[%clk 1:59:40]} 2. Nf3 1/2-1/2')
    moves = ["e2e4", "e7e5", "g1f3"]
    rows = [
        dict(ply=i, uci=uci, qualified=i == 1, side="black" if i % 2 else "white",
             reason="pre_start", move_number=i // 2 + 1, san=san)
        for i, (uci, san) in enumerate(zip(moves, ["e4", "e5", "Nf3"]))
    ]
    state = dict(status="completed", mode="live", match_id="game", bundle_sha256="sha",
                 move_records=rows, result="1/2-1/2")
    source = dict(result="1/2-1/2", moves=moves)
    missing = compare_source(state, source, "game", "sha")
    visits = []

    def predict(position):
        prefix = chess.pgn.read_game(io.StringIO(position["pgn"]))
        visits.append([n.clock() for n in prefix.mainline()])
        assert prefix.headers["Result"] == "*"
        assert "ECO" not in prefix.headers
        target = moves[len(position["moves"])]
        return dict(moves=[target], forecasts={"model": [1.0]})

    replayed, totals = replay(predict, pgn, missing)
    assert visits == [[], [7195.0, 7180.0]]
    assert [r["ply"] for r in replayed] == [0, 2]
    assert totals == {"model": {"n": 2, "top1": 2, "top3": 2}}
    with pytest.raises(ValueError, match="must agree"):
        compare_source(state, dict(source, moves=moves[::-1]), "game", "sha")

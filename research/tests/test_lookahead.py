import math
from types import SimpleNamespace

import chess
import chess.engine
import numpy as np
import pytest
from human_chess.lookahead import analyze, beam_lines


class Policy:
    def __init__(self):
        self.calls = []

    def probabilities(self, position, legal):
        self.calls.append(position)
        return np.ones(len(legal)) / len(legal)


def test_rollouts_are_legal_prefix_only_and_joint_probability_is_product():
    board = chess.Board()
    root = {m.uci(): 1 / 20 for m in board.legal_moves}
    policy = Policy()
    lines = beam_lines(board, [], policy, root, 2700, 2750, board.fen(), depth=5)
    assert len(lines) == 3
    assert len(policy.calls) == 12  # Root probabilities reused; three retained paths per depth.
    for line in lines:
        cursor = board.copy()
        joint = 1.0
        assert len(line["steps"]) == 5
        for step in line["steps"]:
            move = chess.Move.from_uci(step["uci"])
            assert move in cursor.legal_moves
            assert step["san"] == cursor.san(move)
            joint *= step["probability"]
            assert step["joint_probability"] == pytest.approx(joint)
            cursor.push(move)
            assert cursor.fen() == step["fen"]
        assert line["probability"] == pytest.approx(joint)
    for call in policy.calls:
        cursor = chess.Board(call["initial_fen"])
        assert len(call["prefix"]) in range(1, 5)
        for move in call["prefix"]:
            cursor.push_uci(move)
        assert call["fen"] == cursor.fen()
        assert call["white_elo"] == 2700 and call["black_elo"] == 2750


def test_rollouts_stop_on_update_and_preserve_terminal_paths():
    board = chess.Board()
    assert beam_lines(board, [], Policy(), {}, 1, 2, board.fen(), is_current=lambda: False) is None
    mate = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
    assert beam_lines(mate, [], Policy(), {}, 1, 2, mate.fen()) == [
        dict(steps=[], probability=1.0, terminal=True)
    ]


@pytest.mark.parametrize("value", [-0.1, math.nan, 0, 2])
def test_reject_invalid_distributions(value):
    board = chess.Board()
    root = {m.uci(): value for m in board.legal_moves}
    with pytest.raises(ValueError, match="probabilities"):
        beam_lines(board, [], Policy(), root, 1, 2, board.fen())


def test_budget_bounds():
    with pytest.raises(ValueError, match="budget"):
        beam_lines(chess.Board(), [], Policy(), {}, 1, 2, chess.STARTING_FEN, depth=9)


def test_engine_pv_evaluations_are_from_white_and_bounded():
    policy = Policy()
    board = chess.Board()
    moves = sorted(m.uci() for m in board.legal_moves)

    class Engine:
        def analyse(self, board, limit, **kwargs):
            assert limit.nodes == 1_000_000 and limit.time == 1
            assert kwargs["multipv"] == 3
            return [
                dict(
                    pv=[chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5")],
                    score=chess.engine.PovScore(chess.engine.Cp(42), chess.BLACK),
                    depth=14,
                    nodes=1_000,
                )
            ]

    predictor = SimpleNamespace(
        challenger=policy,
        engine=Engine(),
        bundle=dict(
            primary_model="dsc-150m",
            expected_white="1",
            expected_black="2",
            players={"1": {"rating": 2700}, "2": {"rating": 2750}},
        ),
    )
    forecast = dict(key="key", ply=0, moves=moves, forecasts={"dsc-150m": [1 / 20] * 20})
    result = analyze(predictor, dict(fen=board.fen(), moves=[]), forecast)
    option = result["engine_options"][0]
    assert option["white_cp"] == -42 and option["white_mate"] is None
    assert option["human_probability"] == pytest.approx(1 / 20)
    assert option["human_rank"] == moves.index("e2e4") + 1
    assert option["legal_move_count"] == 20 and option["human_model"] == "dsc-150m"
    assert [p["san"] for p in option["pv"]] == ["e4", "e5"]

import copy
import json
import math

import chess
import numpy as np
import pytest
from human_chess.challenger_benchmark import load_corpus
from human_chess.challenger_metrics import paired_compare, score, summarize
from human_chess.challenger_policies import align_distribution, prefix_board
from human_chess.data import digest


def record(game, ply, hit=1, loss=0.2, player='one'):
    return dict(game_id=game, ply=ply, target='e2e4', player=player,
                hit1=hit, hit3=1, nll=loss, brier=0.1)


def test_score_uses_move_order_and_target_not_lexical_order():
    result = score(['z', 'a', 'b', 'c'], [.1, .6, .2, .1], 'a')
    assert result == pytest.approx(dict(hit1=1, hit3=1, nll=-math.log(.6), brier=.22))
    assert score(['z', 'a', 'b', 'c'], [.4, .3, .2, .1], 'c')['hit3'] == 0
    assert score(['z', 'a'], [.5, .5], 'z')['hit1'] == 1
    assert score(['z', 'a'], [.5, .5], 'a')['hit1'] == 0
    assert score(['z', 'a'], [1., 0.], 'a')['nll'] == pytest.approx(-math.log(1e-15))


@pytest.mark.parametrize('moves,p,target', [
    ([], [], 'a'), (['a', 'a'], [.5, .5], 'a'), (['a'], [.5, .5], 'a'),
    (['a', 'b'], [float('inf'), 0], 'a'), (['a', 'b'], [float('nan'), 1], 'a'),
    (['a', 'b'], [-.1, 1.1], 'a'), (['a', 'b'], [.4, .4], 'a'),
    (['a', 'b'], [.4, .6], 'c'), (['a', 'b'], [[.4, .6]], 'a'),
])
def test_invalid_distributions_fail(moves, p, target):
    with pytest.raises(ValueError):
        score(moves, p, target)


def test_macro_is_player_balanced_and_games_are_distinct():
    records = [record('a', i, player='one') for i in range(3)] + [record('b', 0, hit=0, player='two')]
    result = summarize(records)
    assert result['n'] == 4 and result['games'] == 2
    assert result['top1'] == .75 and result['player_macro_top1'] == .5
    with pytest.raises(ValueError):
        summarize(records + [records[0]])


def test_paired_alignment_and_cluster_bootstrap():
    base = [record('a', i, hit=0, loss=1) for i in range(4)] + [record('b', 0, hit=1, loss=1)]
    challenger = [record('a', i, hit=1, loss=.5) for i in range(4)] + [record('b', 0, hit=0, loss=2)]
    result = paired_compare(base, list(reversed(challenger)))
    assert result['top1_delta'] == pytest.approx(.6)
    assert result['nll_delta'] == pytest.approx(-.2)
    # Resampling whole games permits only deltas -1,.6,+1 in this fixture.
    assert result['top1_delta_ci'] == [-1., 1.]
    assert result['nll_delta_ci'] == [-.5, 1.]
    assert result == paired_compare(base, challenger)
    one = paired_compare(base[:4], challenger[:4])
    assert one['games'] == 1 and one['top1_delta_ci'] is None
    assert one['top1_delta'] == 1


def test_pairing_rejects_duplicates_missing_or_changed_targets():
    base = [record('a', 0), record('b', 0)]
    for bad in [base[:1], [base[0], base[0]], [dict(base[0], target='d2d4'), base[1]]]:
        with pytest.raises(ValueError):
            paired_compare(base, bad)
    with pytest.raises(ValueError):
        paired_compare([], [])
    with pytest.raises(ValueError):
        paired_compare(base, base, samples=0)


def test_prefix_integrity_and_full_legal_coverage():
    board = chess.Board()
    initial = board.fen()
    board.push_uci('e2e4')
    position = dict(initial_fen=initial, prefix=['e2e4'], fen=board.fen())
    assert prefix_board(position).turn == chess.BLACK
    assert prefix_board(position).move_stack == [chess.Move.from_uci('e2e4')]
    contaminated = copy.deepcopy(position)
    contaminated['prefix'].append('e7e5')
    with pytest.raises(ValueError):
        prefix_board(contaminated)
    moves = [m.uci() for m in board.legal_moves]
    p = {m: 1 / len(moves) for m in moves}
    assert sum(align_distribution(board, list(reversed(moves)), p)) == pytest.approx(1)
    with pytest.raises(ValueError):
        align_distribution(board, moves, {moves[0]: 1.})


def test_corpus_or_config_mutation_fails(tmp_path):
    corpus = tmp_path / 'corpus.jsonl'
    corpus.write_text('{}\n')
    config = dict(out=str(tmp_path))
    manifest = dict(config=config, corpus_sha256=digest(corpus))
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    assert load_corpus(config)[0] == [{}]
    corpus.write_text('{"future":true}\n')
    with pytest.raises(ValueError):
        load_corpus(config)
    corpus.write_text('{}\n')
    with pytest.raises(ValueError):
        load_corpus(dict(config, altered=True))


def test_score_is_invariant_under_joint_move_probability_permutation():
    moves = ['z', 'a', 'b', 'c']
    probabilities = [.1, .6, .2, .1]
    expected = score(moves, probabilities, 'a')
    for order in [[3, 1, 0, 2], [1, 2, 3, 0]]:
        assert score([moves[i] for i in order], [probabilities[i] for i in order], 'a') == pytest.approx(expected)


def test_paired_bootstrap_matches_independent_game_enumeration():
    base = [record('a', 0, 0), record('b', 0, 1), record('b', 1, 1), record('c', 0, 0)]
    challenger = [record('a', 0, 1), record('b', 0, 0), record('b', 1, 1), record('c', 0, 1)]
    rng = np.random.default_rng(42)
    grouped = [[1], [-1, 0], [1]]
    deltas = [np.mean(sum((grouped[i] for i in indices), [])) for indices in rng.integers(0, 3, (2000, 3))]
    assert paired_compare(base, challenger)['top1_delta_ci'] == pytest.approx(np.quantile(deltas, [.025, .975]))


def test_contiguous_projection_preserves_reference_mathematics():
    torch = pytest.importorskip('torch')
    pytest.importorskip('chessds_dsc')
    from chessds_dsc.encoding import TOKEN_DIM
    from chessds_dsc.model import DSCConfig, DSCModel
    from human_chess.challenger_policies import contiguous_dsc_embedding

    torch.manual_seed(71)
    model = DSCModel(DSCConfig(width=32, n_layers=1, elo_dim=8, cond_dim=8))
    tokens = torch.randint(0, 2, (2, 64, TOKEN_DIM), dtype=torch.uint8)
    cond = torch.randn(2, 24)
    assert not model.in_proj.weight[:, :TOKEN_DIM].is_contiguous()
    reference = model.embed(tokens, cond)
    actual = contiguous_dsc_embedding(model, tokens, cond)
    torch.testing.assert_close(actual, reference)

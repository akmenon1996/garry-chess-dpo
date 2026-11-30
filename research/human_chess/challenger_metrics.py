"""Validated scoring and paired whole-game uncertainty, with explicit alignment."""

from collections import defaultdict

import numpy as np


def score(moves, probabilities, target):
    p = np.asarray(probabilities, dtype=float)
    if (not moves or len(set(moves)) != len(moves) or p.shape != (len(moves),)
            or not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum() - 1) > 1e-5
            or target not in moves):
        raise ValueError('Invalid target or probability distribution')
    y = moves.index(target)
    order = np.argsort(-p, kind='stable')
    truth = np.zeros(len(p))
    truth[y] = 1
    return dict(hit1=int(order[0] == y), hit3=int(y in order[:3]),
                nll=float(-np.log(max(p[y], 1e-15))), brier=float(np.square(p - truth).sum()))


def indexed(records):
    result = {}
    for record in records:
        key = record['game_id'], record['ply']
        if key in result:
            raise ValueError('Duplicate decision')
        if not all(np.isfinite(record[k]) for k in ['hit1', 'hit3', 'nll', 'brier']):
            raise ValueError('Nonfinite score')
        result[key] = record
    if not result:
        raise ValueError('No decisions')
    return result


def summarize(records):
    indexed(records)
    result = dict(n=len(records), games=len({r['game_id'] for r in records}),
                  top1=float(np.mean([r['hit1'] for r in records])),
                  top3=float(np.mean([r['hit3'] for r in records])),
                  nll=float(np.mean([r['nll'] for r in records])),
                  brier=float(np.mean([r['brier'] for r in records])))
    if all('player' in r for r in records):
        grouped = defaultdict(list)
        for row in records:
            grouped[row['player']].append(row['hit1'])
        result['player_macro_top1'] = float(np.mean([np.mean(v) for v in grouped.values()]))
    return result


def paired_compare(base, challenger, samples=2000, seed=42):
    a, b = indexed(base), indexed(challenger)
    if set(a) != set(b) or samples < 1:
        raise ValueError('Decision sets differ or invalid bootstrap count')
    games = defaultdict(list)
    for key in sorted(a):
        if a[key]['target'] != b[key]['target']:
            raise ValueError('Targets differ')
        games[key[0]].append([b[key]['hit1'] - a[key]['hit1'], b[key]['nll'] - a[key]['nll']])
    values = [np.asarray(v) for v in games.values()]
    counts = np.asarray([len(v) for v in values])
    sums = np.asarray([v.sum(axis=0) for v in values])
    delta = sums.sum(axis=0) / counts.sum()
    result = dict(n=len(a), games=len(games), top1_delta=float(delta[0]), nll_delta=float(delta[1]),
                  top1_delta_ci=None, nll_delta_ci=None)
    if len(games) >= 2:
        rng = np.random.default_rng(seed)
        sampled = rng.integers(0, len(games), size=(samples, len(games)))
        boot = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None]
        intervals = np.quantile(boot, [.025, .975], axis=0)
        result['top1_delta_ci'] = intervals[:, 0].tolist()
        result['nll_delta_ci'] = intervals[:, 1].tolist()
    return result

"""Same-position retrospective policy comparison, isolated from the live recorder."""

import argparse
import json
import platform
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from .challenger_metrics import paired_compare, score, summarize
from .challenger_policies import load_policy, prefix_board, synchronize
from .data import digest
from .live import position_key, read_events


def download_models(config):
    from chessds_dsc.registry import fetch, resolve
    from huggingface_hub import hf_hub_download

    paths = {}
    for spec in config['policies']:
        if spec['name'].startswith('dsc-'):
            checkpoint, _ = fetch(resolve(spec['name']), cache_dir_=Path(config['cache']) / 'dsc')
        else:
            checkpoint = Path(hf_hub_download(
                'UofTCSSLab/Maia3-79M', 'maia3-79m.pt', revision=spec['model_revision'],
                cache_dir=Path(config['cache']) / 'hf'))
            if digest(checkpoint) != spec['expected_sha256']:
                raise ValueError('Downloaded checkpoint fingerprint differs')
        paths[spec['name']] = dict(path=str(checkpoint), sha256=digest(checkpoint))
    return paths


def read_jsonl(path):
    with Path(path).open() as source:
        return [json.loads(line) for line in source]


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def build_corpus(config):
    old = Path(config['baseline_data']).resolve()
    out = Path(config['out']).resolve()
    rows = []
    sources = {}

    def track(path):
        sources[str(path.resolve())] = digest(path)
        return path

    pilot = old / 'six-month-pilot'
    games = {g['id']: g for g in read_jsonl(track(pilot / 'normalized/games.jsonl'))}
    predictions = defaultdict(dict)
    for r in read_jsonl(track(pilot / 'evaluation/fold-2/predictions.jsonl')):
        key = (r['game_id'], r['ply'])
        if r['model'] in predictions[key]:
            raise ValueError('Duplicate archived baseline prediction')
        predictions[key][r['model']] = r
    for r in read_jsonl(track(pilot / 'features/decisions-human.jsonl')):
        if not config['broader_from'] <= r['date'] < config['broader_until']:
            continue
        game = games[r['game_id']]
        base = predictions[(r['game_id'], r['ply'])]
        distributions = {}
        for name in config['baselines']:
            pred = base[name]
            if pred['target'] != r['target'] or set(pred['moves']) != set(r['moves']):
                raise ValueError('Archived baseline target/support mismatch')
            by_move = dict(zip(pred['moves'], pred['probabilities'], strict=True))
            distributions[name] = [by_move[m] for m in r['moves']]
        white, black = r['own_elo'], r['opponent_elo']
        if r['turn'] == 'black':
            white, black = black, white
        rows.append(dict(game_id=r['game_id'], date=r['date'], ply=r['ply'],
                         player=r['player'], suite='broader_october', phase=r['phase'],
                         target=r['target'], moves=r['moves'], baselines=distributions,
                         position=dict(initial_fen=game['fen'], prefix=game['moves'][:r['ply']],
                                       fen=r['fen'], white_elo=white, black_elo=black,
                                       format=r['format'])))
    live = old / 'live-2026-11-30'
    bundle = json.loads(track(live / 'frozen-final/bundle.json').read_text())
    for round_number, as_of in [('4', '2026-11-28'), ('5', '2026-11-29')]:
        with track(live / f'game{round_number}.pgn').open() as source:
            game = chess.pgn.read_game(source)
        if game is None or game.errors:
            raise ValueError('Invalid match PGN')
        initial_fen = game.board().fen()
        nodes = list(game.mainline())
        events_path = track(live / f'validation-game{round_number}/events.jsonl')
        events = read_events(events_path)
        commits = {e['prediction_seq'] for e in events if e['kind'] == 'prediction_committed'}
        forecasts = {}
        for e in events:
            if e['kind'] == 'prediction' and e['seq'] in commits:
                forecast = e['forecast']
                if forecast['ply'] in forecasts:
                    raise ValueError('Duplicate match baseline prediction')
                forecasts[forecast['ply']] = forecast
        board = game.board()
        prefix = []
        for ply, node in enumerate(nodes):
            pred = forecasts[ply]
            if pred['key'] != position_key(initial_fen, prefix):
                raise ValueError('Archived forecast belongs to a different PGN prefix')
            # Exactly the ratings supplied to the already-frozen baseline.
            white = bundle['players'][game.headers['WhiteFideId']]['rating']
            black = bundle['players'][game.headers['BlackFideId']]['rating']
            rows.append(dict(game_id='match-game-' + round_number, date=as_of, ply=ply,
                             player=pred['player'], suite='gukesh_sindarov',
                             phase='opening' if ply < 16 else 'later', target=node.move.uci(),
                             moves=pred['moves'], baselines={k: pred['forecasts'][k]
                                                          for k in config['baselines']},
                             position=dict(initial_fen=initial_fen, prefix=list(prefix),
                                           fen=board.fen(), white_elo=white, black_elo=black,
                                           format='classical')))
            prefix.append(node.move.uci())
            board.push(node.move)
    seen = set()
    for row in rows:
        key = row['game_id'], row['ply']
        if key in seen:
            raise ValueError('Duplicate evaluation decision')
        seen.add(key)
        board = prefix_board(row['position'])
        if row['target'] not in row['moves'] or set(row['moves']) != {m.uci() for m in board.legal_moves}:
            raise ValueError('Invalid corpus target/legal moves')
        if len(row['position']['prefix']) != row['ply']:
            raise ValueError('Prefix includes wrong number of moves')
        for spec in config['policies']:
            if row['date'] <= spec['evaluation_after']:
                raise ValueError('Evaluation is not after the audited training boundary')
        for probs in row['baselines'].values():
            score(row['moves'], probs, row['target'])
    out.mkdir(parents=True, exist_ok=True)
    dest = out / 'corpus.jsonl'
    if dest.exists():
        raise ValueError('Corpus already exists; use a new output directory')
    dest.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    manifest = dict(created_at=datetime.now(UTC).isoformat(), config=config,
                    corpus_sha256=digest(dest), sources=sources, n=len(rows),
                    suites={s: dict(n=len([r for r in rows if r['suite'] == s]),
                                    games=len({r['game_id'] for r in rows if r['suite'] == s}),
                                    players=len({r['player'] for r in rows if r['suite'] == s}))
                            for s in sorted({r['suite'] for r in rows})},
                    cautions=['Retrospective developmental comparison, not a new untouched final test.',
                              'DSC temporal boundary is based on the authors\' post-training F0b assertion; exact training manifest is unpublished.',
                              'Broader sample has limited player coverage; do not generalize to the whole top200.',
                              'Archived baseline latency was not measured under this benchmark; no speedup claim against baseline.',
                              'Stockfish baseline is a100000-node all-legal-MultiPV distribution, not unrestricted engine search.',
                              'No target move, future continuation or game result is passed into policy adapters.'])
    write_json(out / 'manifest.json', manifest)
    return manifest


def load_corpus(config):
    out = Path(config['out'])
    manifest = json.loads((out / 'manifest.json').read_text())
    if manifest['config'] != config or digest(out / 'corpus.jsonl') != manifest['corpus_sha256']:
        raise ValueError('Benchmark config/corpus fingerprint changed')
    return read_jsonl(out / 'corpus.jsonl'), manifest


def run_policy(config, name, device):
    rows, manifest = load_corpus(config)
    spec = next(s for s in config['policies'] if s['name'] == name)
    output = Path(config['out']) / f'{name}-{device}'
    if output.exists():
        raise ValueError('Run already exists; preserve previous results')
    output.mkdir(parents=True)
    started = time.perf_counter()
    policy = load_policy(spec, config['cache'], device, config['threads'])
    synchronize(device)
    load_seconds = time.perf_counter() - started
    for row in rows[:config['warmup_positions']]:
        policy.probabilities(row['position'], row['moves'])
    synchronize(device)
    with (output / 'predictions.jsonl').open('w') as dest:
        for i, row in enumerate(rows):
            synchronize(device)
            start = time.perf_counter()
            probabilities = policy.probabilities(row['position'], row['moves'])
            synchronize(device)
            seconds = time.perf_counter() - start
            result = {k: row[k] for k in ['game_id', 'date', 'ply', 'player', 'suite', 'phase', 'target']}
            result.update(score(row['moves'], probabilities, row['target']))
            result.update(seconds=seconds, probabilities=probabilities, moves=row['moves'])
            dest.write(json.dumps(result) + '\n')
            if (i + 1) % 100 == 0:
                dest.flush()
                print(f'{name}/{device}: {i + 1}/{len(rows)}', flush=True)
    write_json(output / 'run.json', dict(policy=policy.metadata, device=device,
                                        corpus_sha256=manifest['corpus_sha256'],
                                        predictions_sha256=digest(output / 'predictions.jsonl'),
                                        load_seconds=load_seconds, warmup_positions=config['warmup_positions'],
                                        platform=platform.platform(), threads=config['threads'],
                                        timed_work='Prefix reconstruction, encoding, forward pass, legal normalization and GPU synchronization; excludes model loading/download/warmup.'))
    return dict(model=name, device=device, n=len(rows), output=str(output))


def baseline_speed(config):
    """Re-measure the frozen hybrid on a fixed representative subset, without fitting."""
    import chess.engine

    from .experiment import probabilities
    from .features import vectors
    from .policy import MaiaPolicy

    rows, manifest = load_corpus(config)
    pilot = Path(config['baseline_data']) / 'six-month-pilot'
    old_run = json.loads((pilot / 'run.json').read_text())
    settings = old_run['config']
    engine_path = Path(settings['engine'])
    if not engine_path.is_absolute():
        engine_path = Path(config['baseline_data']).parent / engine_path
    if digest(engine_path) != old_run['engine']['binary_sha256']:
        raise ValueError('Baseline engine fingerprint changed')
    model = json.loads((pilot / 'evaluation/fold-2/models.json').read_text())['hybrid']
    checkpoint_dir = Path(settings['checkpoint_dir'])
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = Path(config['baseline_data']).parent / checkpoint_dir
    policy = MaiaPolicy(checkpoint_dir, settings['policy_kind'], 'cpu')
    if policy.metadata['checkpoint_sha256'] != old_run['policy']['policy']['checkpoint_sha256']:
        raise ValueError('Baseline policy fingerprint changed')
    selected = []
    for suite in ['broader_october', 'gukesh_sindarov']:
        available = [r for r in rows if r['suite'] == suite]
        selected.extend(available[i] for i in np.linspace(0, len(available) - 1, 32, dtype=int))
    elapsed, differences = [], []
    with chess.engine.SimpleEngine.popen_uci(str(engine_path.resolve())) as engine:
        engine.configure({'Threads': 1, 'Hash': 32})

        def predict(row):
            board = prefix_board(row['position'])
            info = engine.analyse(board, chess.engine.Limit(nodes=settings['nodes']),
                                  multipv=board.legal_moves.count(), game=object())
            candidates = [dict(move=i['pv'][0].uci(), cp=i['score'].pov(board.turn).score(mate_score=100000)) for i in info]
            candidates.sort(key=lambda c: (-c['cp'], c['move']))
            moves = [c['move'] for c in candidates]
            if set(moves) != set(row['moves']):
                raise ValueError('Baseline engine returned incomplete legal moves')
            own, opp = row['position']['white_elo'], row['position']['black_elo']
            if board.turn == chess.BLACK:
                own, opp = opp, own
            features = dict(player=row['player'], moves=moves, x=vectors(board, candidates, None),
                            human_probs=policy.probabilities(board.fen(), moves, own, opp))
            p = probabilities(features, model)
            by_move = dict(zip(moves, p, strict=True))
            return np.asarray([by_move[m] for m in row['moves']])

        for row in selected[:5]:
            predict(row)
        for _ in range(2):
            for row in selected:
                start = time.perf_counter()
                p = predict(row)
                elapsed.append(time.perf_counter() - start)
                differences.append(float(np.max(np.abs(p - row['baselines']['hybrid']))))
    result = dict(positions=len(selected), repeats=2, n=len(elapsed),
                  p50=float(np.median(elapsed)), p95=float(np.quantile(elapsed, .95)),
                  mean=float(np.mean(elapsed)), corpus_sha256=manifest['corpus_sha256'],
                  max_archived_probability_difference=max(differences),
                  scope='32 equally spaced positions from each suite; CPU Maia2 plus100000-node Stockfish and hybrid scoring; not full464-position latency.')
    write_json(Path(config['out']) / 'baseline-speed.json', result)
    return result


def report(config):
    rows, manifest = load_corpus(config)
    by_model = {}
    latencies = {}
    for name in config['baselines']:
        by_model[name] = [dict({k: r[k] for k in ['game_id', 'ply', 'player', 'target', 'suite', 'phase']},
                               **score(r['moves'], r['baselines'][name], r['target'])) for r in rows]
    for spec in config['policies']:
        for device in config['devices']:
            key = spec['name'] + '-' + device
            folder = Path(config['out']) / key
            run = json.loads((folder / 'run.json').read_text())
            if run['corpus_sha256'] != manifest['corpus_sha256'] or digest(folder / 'predictions.jsonl') != run['predictions_sha256']:
                raise ValueError('Run fingerprint mismatch')
            records = read_jsonl(folder / 'predictions.jsonl')
            paired_compare(by_model['hybrid'], records, samples=config['bootstrap_samples'])
            by_model[key] = records
            elapsed = [r['seconds'] for r in records]
            latencies[key] = dict(p50=float(np.median(elapsed)), p95=float(np.quantile(elapsed, .95)),
                                  mean=float(np.mean(elapsed)), load_seconds=run['load_seconds'])
    suites = {}
    for suite in ['all', 'broader_october', 'gukesh_sindarov']:
        selected = {m: [r for r in rec if suite == 'all' or r['suite'] == suite]
                    for m, rec in by_model.items()}
        suites[suite] = dict(metrics={m: summarize(rec) for m, rec in selected.items()},
                            vs_hybrid={m: paired_compare(selected['hybrid'], rec, samples=config['bootstrap_samples'])
                                       for m, rec in selected.items() if m != 'hybrid'})
    parity = {}
    for spec in config['policies']:
        if not {'cpu', 'mps'} <= set(config['devices']):
            continue
        cpu_index = {(r['game_id'], r['ply']): r for r in by_model[spec['name'] + '-cpu']}
        gpu_index = {(r['game_id'], r['ply']): r for r in by_model[spec['name'] + '-mps']}
        cpu = [cpu_index[k] for k in sorted(cpu_index)]
        gpu = [gpu_index[k] for k in sorted(cpu_index)]
        parity[spec['name']] = dict(
            max_abs_probability_difference=float(max(np.max(np.abs(np.array(c['probabilities']) - np.array(g['probabilities']))) for c, g in zip(cpu, gpu, strict=True))),
            top1_disagreements=sum(int(np.argmax(c['probabilities']) != np.argmax(g['probabilities'])) for c, g in zip(cpu, gpu, strict=True)))
        parity[spec['name']]['passed'] = (parity[spec['name']]['max_abs_probability_difference'] <= 1e-4
                                        and parity[spec['name']]['top1_disagreements'] == 0)
    result = dict(manifest=manifest, suites=suites, latency_seconds=latencies, cpu_mps_parity=parity)
    speed_path = Path(config['out']) / 'baseline-speed.json'
    if speed_path.exists():
        speed = json.loads(speed_path.read_text())
        if speed['corpus_sha256'] != manifest['corpus_sha256']:
            raise ValueError('Baseline speed uses different corpus')
        result['baseline_latency_seconds'] = speed
    result['per_match_game'] = {
        game: {m: summarize([r for r in rec if r['game_id'] == game]) for m, rec in by_model.items()}
        for game in ['match-game-4', 'match-game-5']}
    write_json(Path(config['out']) / 'report.json', result)
    if not all(p['passed'] for p in parity.values()):
        raise ValueError('CPU/GPU parity failed; report retained for diagnosis, not acceptance')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('action', choices=['download', 'prepare', 'run', 'baseline-speed', 'report'])
    parser.add_argument('--model')
    parser.add_argument('--device', choices=['cpu', 'mps'])
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.action == 'download':
        print(json.dumps(download_models(config)))
    elif args.action == 'prepare':
        result = build_corpus(config)
        print(json.dumps({k: result[k] for k in ['n', 'suites', 'corpus_sha256']}))
    elif args.action == 'run':
        if not args.model or not args.device:
            parser.error('run requires --model and --device')
        print(json.dumps(run_policy(config, args.model, args.device)))
    elif args.action == 'baseline-speed':
        print(json.dumps(baseline_speed(config)))
    else:
        result = report(config)
        print(json.dumps(dict(n=result['manifest']['n'], metrics=result['suites']['all']['metrics'],
                              latency=result['latency_seconds'], parity=result['cpu_mps_parity'])))


if __name__ == '__main__':
    main()

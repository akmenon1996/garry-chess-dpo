"""Pinned official policy adapters; inputs contain only a pre-move position."""

import contextlib
import io
import types
from pathlib import Path

import chess
import numpy as np

from .data import digest


def contiguous_dsc_embedding(self, tokens, cond):
    """Same projection; materialize sliced weights for the torch2.8 MPS backend."""
    import torch
    import torch.nn.functional as functional

    features = tokens.to(torch.float32) * self.token_scale
    width = features.shape[-1]
    return (functional.linear(features, self.in_proj.weight[:, :width].contiguous(), self.in_proj.bias)
            + functional.linear(cond, self.in_proj.weight[:, width:].contiguous()).unsqueeze(1)
            + self.square_emb)


def prefix_board(position):
    board = chess.Board(position['initial_fen'])
    for move in position['prefix']:
        board.push_uci(move)
    if not board.is_valid() or board.fen() != position['fen']:
        raise ValueError('Prefix does not reconstruct the recorded position')
    return board


def align_distribution(board, moves, distribution):
    legal = {m.uci() for m in board.legal_moves}
    if len(set(moves)) != len(moves) or set(moves) != legal or set(distribution) != legal:
        raise ValueError('Expected exactly the complete legal move distribution')
    p = np.asarray([distribution[m] for m in moves], dtype=float)
    if not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum() - 1) > 1e-5:
        raise ValueError('Invalid policy distribution')
    # Remove floating-point normalization error, never truncate candidate support.
    return (p / p.sum()).tolist()


class DSCPolicy:
    def __init__(self, spec, cache_dir, device):
        from chessds_dsc import DSC
        from chessds_dsc.registry import resolve

        self.device = device
        self.model = DSC.load(spec['name'], cache_dir=Path(cache_dir) / 'dsc',
                              device=device, local_files_only=True)
        parity = None
        if device == 'mps':
            # This backend misreads the upstream embed()'s noncontiguous column slices.
            # Keep the upstream source and parameters intact; change only tensor layout.
            self.model.model.embed = types.MethodType(contiguous_dsc_embedding, self.model.model)
            reference = DSC.load(spec['name'], cache_dir=Path(cache_dir) / 'dsc',
                                 device='cpu', local_files_only=True)
            probes = [chess.Board(), chess.Board('7k/P7/8/8/8/8/7p/7K w - - 0 1')]
            history = chess.Board()
            for move in ['e2e4', 'c7c5', 'g1f3', 'd7d6', 'd2d4', 'c5d4', 'f3d4']:
                history.push_uci(move)
            probes.append(history)
            errors = []
            for board in probes:
                a = reference.predict(board, white_elo=2700, black_elo=2650).moves
                b = self.model.predict(board, white_elo=2700, black_elo=2650).moves
                if set(a) != set(b):
                    raise ValueError('DSC GPU legal support differs from CPU')
                errors.append(max(abs(a[m] - b[m]) for m in a))
            parity = max(errors)
            if parity > 1e-4:
                raise ValueError('DSC GPU startup parity failed; use CPU')
            del reference
        entry = resolve(spec['name'])
        checkpoint = Path(cache_dir) / 'dsc' / entry.id / entry.weights
        self.metadata = dict(spec, checkpoint_sha256=digest(checkpoint),
                             parameters=entry.parameters, checkpoint_bytes=checkpoint.stat().st_size,
                             history_positions=7, rating_policy='Recorded FIDE ratings, unconverted',
                             mps_workaround='Contiguous sliced embedding projection weights' if device == 'mps' else None,
                             startup_cpu_parity_max_abs=parity)

    def probabilities(self, position, moves):
        board = prefix_board(position)
        pred = self.model.predict(board, white_elo=position['white_elo'],
                                  black_elo=position['black_elo'], time_control=position['format'],
                                  rating_system='fide', venue='otb', use_history=None)
        return align_distribution(board, moves, pred.moves)


class Maia3Policy:
    def __init__(self, spec, cache_dir, device):
        from maia3.uci import Maia3UCIEngine, parse_args

        checkpoint = Path(cache_dir) / spec['checkpoint']
        if not checkpoint.is_file():
            raise ValueError('Download the pinned Maia-3 checkpoint first')
        if digest(checkpoint) != spec['expected_sha256']:
            raise ValueError('Pinned Maia-3 checkpoint fingerprint changed')
        cfg = parse_args(['--model', spec['name'], '--checkpoint-path', str(checkpoint),
                          '--device', device, '--use-uci-history', '--temperature', '0',
                          '--no-use-amp'])
        self.engine = Maia3UCIEngine(cfg)
        self.device = device
        messages = io.StringIO()
        with contextlib.redirect_stderr(messages):
            self.engine.ensure_model_loaded()
        if 'warning:' in messages.getvalue():
            raise ValueError('Official loader reported unmatched checkpoint keys')
        self.metadata = dict(spec, checkpoint_sha256=digest(checkpoint),
                             checkpoint_bytes=checkpoint.stat().st_size,
                             history_positions=7, rating_policy='Recorded FIDE ratings, unconverted')

    def probabilities(self, position, moves):
        import torch
        from maia3.dataset import get_legal_moves_mask

        board = prefix_board(position)
        engine = self.engine
        command = 'position fen ' + position['initial_fen']
        if position['prefix']:
            command += ' moves ' + ' '.join(position['prefix'])
        engine.cmd_position(command)
        if engine.board.fen() != board.fen():
            raise ValueError('Official history reconstruction failed')
        white = board.turn == chess.WHITE
        own, opp = (position['white_elo'], position['black_elo'])
        if not white:
            own, opp = opp, own
        tokens = engine._tokens_from_history(engine.history).unsqueeze(0).to(self.device)
        own = torch.tensor([int(own)], dtype=torch.long, device=self.device)
        opp = torch.tensor([int(opp)], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            logits = engine.model(tokens, own, opp)[0][0].float()
            mask = get_legal_moves_mask(board, engine.all_moves_dict).to(self.device)
            p = torch.softmax(logits.masked_fill(~mask, float('-inf')), dim=-1).cpu().numpy()
        distribution = {}
        for index in np.flatnonzero(p):
            move = engine._move_from_index(int(index))
            if move is not None:
                distribution[move.uci()] = float(p[index])
        # Retain legal moves even if float32 softmax underflows to zero.
        for move in moves:
            distribution.setdefault(move, 0.0)
        return align_distribution(board, moves, distribution)


def load_policy(spec, cache_dir, device, threads=2):
    import torch

    torch.set_num_threads(threads)
    torch.manual_seed(42)
    if device == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('Apple GPU unavailable; do not silently substitute CPU')
    cls = DSCPolicy if spec['name'].startswith('dsc-') else Maia3Policy
    return cls(spec, cache_dir, device)


def synchronize(device):
    if device == 'mps':
        import torch

        torch.mps.synchronize()

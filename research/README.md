# Personalized human chess: first reproducible baseline

A lightweight pipeline added to the GarryChess-DPO fork. It downloads source files, builds a dated FIDE cohort, audits tournament coverage, scores all legal moves with Stockfish, trains conditional-logit models, and evaluates later games. It does not load or redistribute upstream model weights or datasets. Code falls under the repository's Apache-2.0 license; source data retains its own terms.

## Setup

Run from `research/` with Python 3.11 or newer:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Download Stockfish for your platform from https://stockfishchess.org/download/ and set `ENGINE` to the extracted executable. Keep it under the ignored `data/` directory. Use the same binary and node budget for training and forecasting. The trial used official Stockfish 19, one thread, 32 MB hash, and 20,000 nodes per position across all legal moves. This budget is for a smoke test, not strong reference analysis.

## Acquire and audit

```sh
.venv/bin/python -m human_chess download https://ratings.fide.com/download/standard_rating_list_xml.zip data/raw/fide.zip --license 'FIDE public download; source terms apply'
# Inspect which monthly list the live URL currently represents before setting --as-of.
.venv/bin/python -m human_chess cohort data/raw/fide.zip data/cohort.csv --as-of 2026-11-01 --top 200
.venv/bin/python -m human_chess download https://database.lichess.org/broadcast/lichess_db_broadcast_2026-09.pgn.zst data/raw/2026-09.pgn.zst --license CC-BY-SA-4.0
.venv/bin/python -m human_chess download https://database.lichess.org/broadcast/lichess_db_broadcast_2026-10.pgn.zst data/raw/2026-10.pgn.zst --license CC-BY-SA-4.0
.venv/bin/python -m human_chess ingest data/raw/*.pgn.zst --cohort data/cohort.csv --out data/normalized
```

Downloads write URL, retrieval date, license label and SHA-256 sidecars. Ingestion writes normalized games, coverage for all cohort members (including zero coverage), and source hashes/rejection counts. It matches only explicit FIDE IDs and skips unknown identities, unfinished games, malformed games and variants. Clock availability in coverage counts recorded post-move readings, not usable predecision clocks. Duplicate complete move sequences on the same date with the same identities are collapsed; different same-day identical games may consequently be collapsed. Conflicting/truncated exports require further reconciliation.

The live FIDE URL changes. Preserve its original ZIP and source metadata. November's cohort applied to September games is a retrospective cohort, not a historical top-200 simulation. Broadcast file month and actual game date can differ.

Lichess broadcast data: https://database.lichess.org/#broadcasts (CC BY-SA 4.0). Preserve attribution and applicable share-alike terms when sharing derived game records. FIDE's public download is not an assertion of an open redistribution license. Do not commit source archives or player lists by default.

## Features, training and evaluation

```sh
.venv/bin/python -m human_chess features data/normalized/games.jsonl --cohort data/cohort.csv --engine "$ENGINE" --nodes 20000 --min-ply 20 --max-games-per-month 25 --max-per-game 4 --out data/trial
.venv/bin/python -m human_chess backtest data/trial/decisions.jsonl --train-before 2026-10-01 --test-before 2026-11-01 --out data/trial/backtest
```

Remove sample limits for full processing. Selection takes the earliest games per actual calendar month, so trial sampling is not representative. The engine cache is keyed by binary fingerprint, configuration, starting position and preceding moves; no future moves or recorded continuation are passed to the engine. All legal moves are scored, including human mistakes. Scores are from the mover's perspective; mate scores use a fixed large sentinel and should eventually be modeled separately.

Models compared on identical held-out decisions:

- `engine`: heuristic softmax of centipawn losses, not calibrated human probabilities.
- `general`: learned shared weights on engine loss/rank and move characteristics.
- `personal`: shared model plus regularized player-specific style offsets.
- `context`: personal model plus interactions with predecision clock pressure and a decayed recent-loss estimate.

Weights freeze at the train cutoff. Recent-loss context updates only after prior-date decisions, since same-day ordering is uncertain; in this first version it uses only extracted decisions. No same-day state is learned. Post-move clocks never enter their own prediction. Complex staged time controls have unknown initial clocks rather than guessed values. Later recorded clocks remain usable.

Outputs: model weights, all held-out probabilities, top-1/top-3 accuracy, multiclass Brier score, NLL, calibration buckets, per-player summaries and paired game-bootstrap intervals for personalization's top-1 lift. Training uses a fixed seed. No hyperparameter tuning or validation split is implemented yet; keep a later untouched test period for model development.

## Forecast a new position

```sh
.venv/bin/python -m human_chess predict --model data/trial/backtest/model.json --engine "$ENGINE" --nodes 20000 --player 1503014 --clock 120 --fen 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
```

Unknown players use shared weights. This command accepts FEN only: game repetition history and recent-form state are unavailable, and recent form defaults to zero. It is a smoke-test forecasting interface, not equivalent to replay with complete history.

## Verification

```sh
.venv/bin/python -m pytest tests -q
STOCKFISH="$ENGINE" .venv/bin/python -m pytest tests -q
```

Tests cover deduplication, coverage, stable probabilities, future-label isolation of learned weights, empty splits, and real-engine candidate completeness/predecision clocks.

## Measured trial and remaining work

The initial audit read 64,068 records from the September/October 2026 broadcast files and retained 1,812 games involving 150 of the November top 200; 50 had no games in these files. There were 110,228 cohort-player decisions and 109,489 recorded clock readings. This is two-file coverage, not a complete career corpus.

The bounded feature trial generated 312 decisions, with 212 before October and 100 across 25 October test games. Top-1: engine 48%, general 47%, personal 48%, context 48%. The personalization lift interval includes zero. These tiny, shallow, selected-sample results establish executable plumbing, not model superiority.

Next milestones:

1. Expand historical archives; fix format classification, identity gaps, conflicting exports and dated cohort snapshots.
2. Add rolling validation/test windows, full-history form, player-balanced reporting and phase/time-control slices.
3. Integrate a separately licensed human policy (e.g. Maia), with documented training cutoff, then benchmark the engine-augmented neural model.
4. Improve engine budgets and difficulty features; validate calibration on untouched events.
5. Train a separate human win/draw/loss model; this pipeline currently predicts moves only.

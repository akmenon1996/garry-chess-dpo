# Personalized human chess pipeline

For the isolated Maia-3/DSC comparison and Mac correctness checks, see
[Elite policy benchmark](ELITE_POLICY_BENCHMARK.md). It preserves the frozen live setup.

A runnable research pipeline from public tournament archives to human next-move and outcome forecasts. This fork adds a lightweight implementation under `research/`; it does not use GarryChess-DPO's restricted trained artifacts. Code is subject to repository LICENSE/NOTICE; datasets and optional checkpoints keep their own terms.

## Run the full pilot

Use Python 3.11/3.12 and run from `research/`:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements-policy.txt
.venv/bin/python -m human_chess run configs/six-month-pilot.json
```

Before running, set the config's `engine` to an official Stockfish executable from https://stockfishchess.org/download/ and `cohort` to a dated FIDE cohort CSV. The supplied config uses the existing local November 2026 cohort. To create one:

```sh
.venv/bin/python -m human_chess download https://ratings.fide.com/download/standard_rating_list_xml.zip data/raw/fide.zip --license 'FIDE public download; source terms apply'
# Inspect the live download page's month before setting --as-of.
.venv/bin/python -m human_chess cohort data/raw/fide.zip data/cohort.csv --as-of 2026-11-01 --top 200
```

The FIDE URL changes monthly; preserve the ZIP, retrieval metadata and list date. It is not an open redistribution license. November's top 200 evaluated on earlier games is explicitly retrospective. Historical point-in-time cohort simulation is not implemented.

The pilot downloads May–October 2026 official Lichess broadcast files, verifies cached-file hashes, audits coverage, and samples up to 40 classical games per actual month and eight decisions per game using seed 42. Selection is spread by stable hash instead of taking the earliest games. It uses 100,000 Stockfish nodes per position, one thread, 32 MB hash and all legal moves. Increase sample size and node budget for substantive conclusions. Archive month can differ from game date; the configured date interval applies to actual game dates.

### Source clock units

PGN specifies seconds, but some broadcast tags contain shorthand such as `90+30`. The pilot explicitly declares `90+30 -> 5400+30` and `120+30 -> 7200+30` in `time_control_overrides`. No hidden heuristic converts all small values. Original and effective tags are retained in each decision and the override mapping is in the manifest. Treat these as source-specific curation assumptions requiring audit for other archives; unknown tags stay excluded from a classical-only run. Strict PGN parsing handles staged controls, increments and moves remaining to time control. Format classification is approximate from first-stage time, not a federation-specific rules engine.

## What the run does

1. Download or hash-check sources; normalize complete cohort games using FIDE IDs. Skip unrelated games efficiently and record malformed/variant/unfinished rejections. Keep original files and source manifests.
2. Generate cached engine features and all-legal-move choices. Only the board and preceding moves go to Stockfish. Post-move clock readings never feed their own prediction.
3. Attach probabilities from the pinned official Maia-2 rapid model. Checkpoint SHA-256 and model code/version are recorded. Official release training range ends November 2023; overlapping corpus dates are rejected. This is a documented source claim, not an independent audit of every pretraining record.
4. Train six move models and a separate outcome baseline. Select regularization and probability temperature on validation games only. Freeze weights for test.
5. Test September (train through July, validate August) and October (train through August, validate September), without overlapping test windows. Save per-move forecasts and slice reports.

### Move ablations

- `engine`: centipawn-loss softmax with validation-selected temperature.
- `human`: Maia probabilities with validation-selected temperature.
- `hybrid`: human-policy prior plus learned engine/move features.
- `personal`: hybrid plus regularized player style offsets; sparse and unseen players use shared weights. Minimum profile history is configured in selected training games.
- `clock`: personal model plus clock-pressure interactions.
- `form`: clock model plus decayed result-minus-Elo-expectation from all available prior-date cohort games, including games not sampled for feature extraction.

Form is a performance proxy, not confidence, causality or decision-quality measurement. Same-day observations are withheld because reliable ordering is unavailable. History includes available games across formats and is incomplete; format-specific form and standardized move-quality history remain future work.

Maia-2 was trained on online rapid/blitz, not elite classical games. FIDE ratings are clamped to its supported 1100–2000 bins; the scales differ. This is an explicit domain-transfer baseline, not a model claiming personalized 2800-level understanding. The adapter floors and renormalizes legal-move probabilities and keeps plausible mistakes available. Mate scores currently use a large numeric sentinel.

### Outcome baseline

A separate regularized three-class model predicts White win/draw/Black win from predecision engine assessment, material, clock difference, ratings, game phase and prior form. Result labels are targets only. Training weights each game equally despite repeated positions; temperature uses validation only. Scores are experimental and require further validation. Move-prediction accuracy does not establish outcome calibration.

## Outputs

Under the configured ignored output directory:

- `run.json`: exact config, file hashes, engine configuration, checkpoint metadata, dependency versions and report fingerprint.
- `normalized/coverage.csv`: all cohort members including zero coverage; counts are recorded post-move clocks, not necessarily usable predecision values.
- `features/decisions-human.jsonl`: engine features plus human priors; `engine-cache.sqlite` avoids recomputing known positions.
- `evaluation/fold-N/`: frozen move models, test predictions, outcome parameters/predictions and reports.
- `evaluation/report.json`: aggregate/sliced top-1/top-3, NLL, multiclass Brier, calibration bins/ECE, player-macro accuracy and paired game-bootstrap intervals.
- `RESULTS.md`: short local summary. Statistical intervals do not eliminate sampling and cohort biases.

A later fold can use an earlier test month as validation to simulate rolling deployment. Do not tune global design using the same reported test months and then call them untouched. Keep a new future period for final acceptance.

## Forecast

```sh
.venv/bin/python -m human_chess forecast data/six-month-pilot \
  --engine "$ENGINE" --as-of 2026-11-29 --player 1503014 \
  --own-elo 2823 --opponent-elo 2700 --clock 300 --opponent-clock 600 \
  --fen 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
```

Alternatively use `--pgn game.pgn --ply 30` instead of `--fen`; only the requested prefix is sent to the engine, with predecision clocks reconstructed from that prefix. Supply `--player` explicitly. The forecast requires matching engine/checkpoint fingerprints and a date after the selected model's validation cutoff. FEN-only input cannot reconstruct repetitions. Form uses only corpus games strictly before `--as-of`. JSON forecasts are written to stdout; policy-loader progress goes to stderr. Paths in the config are resolved from the working directory; run the commands from `research/`.

The earlier independent `download`, `cohort`, `ingest`, `features`, `backtest` and `predict` commands remain available for the original simple linear baseline. Its report is a legacy smoke test, not the new six-model benchmark.

## Verification and remaining limits

```sh
.venv/bin/pip install -r requirements.txt
STOCKFISH="$ENGINE" .venv/bin/python -m pytest tests -q
```

Without STOCKFISH, real-engine integration tests skip. CI installs Stockfish and exercises them. Tests cover strict control parsing, source overrides, coverage/deduplication, future-label independence, prior-date history, candidate completeness, clock isolation, sparse-player fallback, split overlap and pretrained-date guards. Optional neural inference is verified locally with the official checkpoint; core CI does not download weights.

Remaining work: wider/historical cohorts, missing-ID reconciliation, source unit audits, conflict/truncated-export reconciliation, per-format form, larger elite datasets and stronger human baselines, independently untouched prospective evaluation, resumable neural enrichment, deeper engine difficulty features, outcome reliability analysis and a user-facing interface. Exact same-day games with identical moves may be collapsed by ingestion. No background training schedule or paid service is configured.

## Sources and attribution

- Lichess official broadcasts: https://database.lichess.org/#broadcasts — **CC BY-SA 4.0**, distinct from the online-game CC0 dataset. Preserve attribution and applicable share-alike requirements when sharing records.
- FIDE downloads: https://ratings.fide.com/download_lists.phtml — source terms apply; raw lists remain local.
- Maia-2: https://github.com/CSSLab/maia2 — pinned source commit in requirements-policy.txt, official library MIT license, separate artifact terms must be respected. No checkpoint redistribution in this fork.
- GarryChess-DPO: upstream LICENSE/NOTICE. Upstream artifacts are not consumed or redistributed.

### Live viewing and optional analysis

The recorder commits and syncs the immediate next-move forecast before doing optional analysis. It then computes three approximate DSC-150M continuations, up to five individual moves each, and a separate Stockfish MultiPV analysis bounded by one million nodes or one second. A new source update cancels further rollout work at inference boundaries. These additions do not change frozen model weights or the primary forecast. Each optional result has its own ledger commit marker.

The public projection includes every observed move and the scorer's qualification decision, per-model top-one/top-three results and played-move probability. Pre-start, late and missing forecasts remain unscored. Pre-game and subsequent experimental WDL estimates are retained independently of move probabilities. PGN clock annotations supply player clocks; missing annotations remain unavailable. Browser ticking is a feed-relative estimate and pauses when recorder updates are stale. All timing claims concern arrival on the public broadcast feed.

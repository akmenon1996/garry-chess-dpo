# Elite policy comparison

This experiment compares the frozen pilot/match models with official Maia-3 79M,
DSC-23M and DSC-150M. It never trains or alters the Game 6 live bundle or its runtime.
Use a separate checkout/environment. Model sources, revisions, evaluation boundary
evidence and checkpoint fingerprints are pinned in `configs/elite-policy-benchmark.json`
and `requirements-challengers.txt`. Code and weight licences are separate; see the
upstream model cards linked in that config.

## Data and interpretation

The fixed corpus has464 decisions:304 sampled decisions from38 October 6–31 games,
covering10 players, plus all160 moves of Gukesh-Sindarov Games 4–5. The two suites are
reported separately as well as pooled. The October decisions and baseline weights
come from fold 2 of the existing pilot. Match baselines are reused from their
hash-verified retrospective ledgers; their form was reconstructed before each game.
Recorded input ratings are held equal across models, with each model's documented
rating encoding. All policies receive a full legal move distribution and the same
pre-move history. No target move, later continuation or final result reaches a policy.

Maia-3's official card states training through July 2025. DSC's authors state that
all training games precede their F0b test period, September 1–October 5, 2026. We use
dates after that entire interval as a conservative boundary. The exact DSC training
manifest is unpublished; this audit relies on the authors' temporal assertion.
Earlier pilot months are excluded. This is a retrospective development comparison,
with limited player coverage, not a new untouched final test or top 200 wide proof.

Scores include top1/top3, NLL, multiclass Brier and player-macro accuracy. Paired 95%
intervals resample whole games, pool their moves and align by unique(game_id,ply).
They do not account for all dependence across games in the same event, nor for
selecting among several challenger models. The two-game match interval is descriptive
only. No hyperparameters or weights are fit on these evaluation positions.

## Reproduce in this workspace

Start in this checkout's `research/`. The supplied config points to the existing
pilot/live data in the sibling `garry-chess-dpo/research/data` folder and the shared
workspace model cache. Change those paths for another machine. Raw games and
per-move outputs stay ignored; the pilot and match artifacts are required inputs.

```sh
uv venv --python python3.12 .venv
uv pip install --python .venv/bin/python -r requirements-challengers.txt
.venv/bin/python -m human_chess.challenger_benchmark configs/elite-policy-benchmark.json download
.venv/bin/python -m human_chess.challenger_benchmark configs/elite-policy-benchmark.json prepare
for model in maia3-79m dsc-23m dsc-150m; do
  for device in cpu mps; do
    .venv/bin/python -m human_chess.challenger_benchmark configs/elite-policy-benchmark.json run --model "$model" --device "$device"
  done
done
.venv/bin/python -m human_chess.challenger_benchmark configs/elite-policy-benchmark.json report
```

GPU execution requires Apple Metal access. CPU-only machines can use a new config
with `devices:["cpu"]`. A new corpus/output directory is required after changing
config. Existing runs are protected against overwrite; preserve failed/partial runs
under a separate name before retrying. Corpus, config, source and output fingerprints
are checked. Unsupported devices fail explicitly.

`baseline-speed` is optional: run that action with the existing Maia2-enabled pilot
interpreter, from this checkout's `research/`. It measures32 equally spaced positions
from each suite twice, with5 warmups, including prefix reconstruction, Stockfish
100,000 node all-legal MultiPV, Maia2 and hybrid scoring. It verifies original engine
and checkpoint fingerprints and reports differences from archived probabilities.
It does not modify the old environment. Challenger latency covers all 464 positions,
including reconstruction/encoding/forward/legal normalization and explicit GPU
synchronization; downloads, load time and5 warmups are reported separately/excluded.
These latency samples differ in size, so avoid exact cross-model speedup claims.

## Mac correctness fix

On this M3 Air, torch 2.8.0 produced drastically incorrect DSC MPS distributions while
CPU inference was sound. The first divergence was in the embedding projection:
upstream slices its projection weight into two noncontiguous column views. Explicit
contiguous copies restore CPU agreement without changing weights or the projection
formula. The workaround is confined to this adapter's MPS embedding method; upstream
source remains unchanged. Startup checks compare CPU/GPU predictions on opening,
history and promotion probes. Full-corpus parity is checked again in the report;
a failed check prevents acceptance. A regression test checks the formula against
the upstream CPU implementation.

The original invalid MPS runs and pre-fix report are preserved separately in the
ignored experiment directory, with `UNSAFE-original` in their names. They are
excluded from accepted metrics. Do not use the unpatched DSC MPS path on this setup.

## Observed result: November 29, 2026

DSC-150M CPU achieved65.1% top1 and90.1% top3 across 464 moves, versus56.7%/84.9% for the
hybrid. NLL decreased from 1.290 to 1.015. On the 304 October decisions it scored66.8% vs57.6%;
on 160 match decisions61.9% vs55.0%. Whole-game pooled top1 lift interval is roughly
+4.7 to +12.9 percentage points. This supports DSC-150M as the leading next candidate;
reserve a larger untouched event/player-balanced test before production promotion.
Tomorrow's original frozen live protocol remains unchanged.

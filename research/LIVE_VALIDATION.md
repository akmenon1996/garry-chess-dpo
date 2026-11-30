# Game 6 prospective validation

Target: Gukesh (White) vs Sindarov (Black), November 30, 2026, 15:00 CET / 14:00 UTC / 06:00 America/Los_Angeles. Scheduled local kickoff is 05:40 Pacific. A separate single results review is scheduled at 15:00 Pacific. The machine must be awake, online and running Codex for kickoff; the detached recorder uses macOS `caffeinate -i` while active, for at most nine hours. It does not wake a sleeping Mac.

## Frozen protocol

Compare engine, human, hybrid, personal, clock and form predictions on identical newly observed moves. Before the match, freeze shared weights/calibration and verified classical profiles. This deployment has 31 Gukesh games and 19 Sindarov games, sampled to 594 training decisions. Profiles fit with fixed shared weights, existing regularization, 25 epochs and seed 42; no championship game is used to fit them. Five completed championship games update result-form state only, using official round-start metadata for dates. No parameters are tuned during the live game.

Local launch details, exact paths and frozen bundle fingerprint are in the user-facing `outputs/chess-live-validation/READY.json`. The local frozen bundle and raw sources are ignored under research/data/live-2026-11-30/. The final bundle SHA-256 is `420734a1d72c1f2709aa76b3d8f5f03ded1c19451574b70de23bd68cd7496fe4`. The original pilot lacked personal profiles for these players; this match-specific preparation repairs that gap rather than claiming the old pilot already validated their styles.

## What qualifies

- A separate collector observes the public feed while local inference runs. The stream is preferred; a public export seeds the scheduled position and acts as a conservative 30-second fallback. Backoff respects rate-limit retry headers. Duplicate snapshots do not cause repeated predictions; stale fallback prefixes are recorded and ignored.
- Raw PGNs and monotonic receipt timestamps go to a single-writer, append-only hash-chained JSONL ledger. Stored source/result/comments never become instructions. Prediction input is board history and clocks already in the observed prefix; engine analysis never receives the future continuation.
- Probabilities are flushed and fsynced before a separate commitment marker is timestamped. A prediction qualifies only when that marker predates the first complete target-move snapshot receipt in the same recording session.
- Warm-start history, late results, missing predictions, batch skips and restart gaps are separate from qualified predictions. Feed corrections are retained; scoring follows the final observed line without backfilling predictions. Rehearsal/preflight records are not prospective evidence and have separate output directories.
- This proves ordering relative to **our receipt of this public feed**, not to the physical board or another faster broadcast. Network delay and stream framing remain limitations. One game cannot establish a reliable personalization advantage.

## Source verification and corrections

Official schedule: https://worldchampionship.fide.com/games . Official time control: https://www.fide.com/salesforce-fide-world-championship-match-2026-schedule-format-and-prize-fund-confirmed/ — 120 minutes for 40 moves, then 30 minutes and 30 seconds per move from move 41. Recorder uses `40/7200:1800+30`.

Lichess tournament: https://lichess.org/api/broadcast/qfkdt8mn ; Game 6 round ID `b0ACq4LF`, expected player IDs `46616543` / `14205483`, expected round `6.1` (round number 6 accepted). Stream: https://lichess.org/api/stream/broadcast/round/b0ACq4LF.pgn?comments=false&clocks=true ; backup: https://lichess.org/api/broadcast/round/b0ACq4LF.pgn?comments=false&clocks=true . Broadcast records retain CC BY-SA 4.0 terms.

The scheduled PGN incorrectly lists a November 11 date and a different time-control string; these are preserved as raw evidence but overridden by verified round schedule and official regulations. The same date issue affects completed match exports, so prior-result form uses round `startsAt`, not the PGN Date tag. Verified metadata also identifies classical games from the Olympiad, Romania, Norway and Chennai that the pilot's strict tag parser missed. A zero additional-time final stage (`40/7200:0+10`) is valid when the rest has a positive increment; an initial zero-time stage remains invalid.

## Commands (from research/)

```sh
# Rebuild profile preparation only into a NEW directory, never overwrite a frozen bundle.
.venv/bin/python -m human_chess prepare-match data/six-month-pilot --event-audit data/live-2026-11-30/event-audit.json --out data/live-2026-11-30/new-bundle
# Update result form only from five completed rounds into another NEW directory:
.venv/bin/python -m human_chess freeze-match-form data/live-2026-11-30/new-bundle --tournament data/live-2026-11-30/tournament.json --match-pgn data/live-2026-11-30/match-before-game6.pgn --history data/six-month-pilot/normalized/games.jsonl --out data/live-2026-11-30/new-final-bundle
# The deployed frozen bundle is listed in READY.json; do not replace it.

# Short connection check, always separate from the real session:
.venv/bin/python -m human_chess live data/live-2026-11-30/frozen-final --out data/live-2026-11-30/new-preflight --mode preflight --max-seconds 20

# Detached kickoff: use the exact command array and working directory in READY.json.
# Inspect or recalculate the real report without changing models:
.venv/bin/python -m human_chess live-report /absolute/path/to/outputs/chess-live-validation/session/events.jsonl
```

The launcher checks the frozen fingerprint, launch window and existing process/ledger before starting. It refuses to mix bundles. Session state and process log are stored in the output folder. Model/checkpoint/engine fingerprints and runtime code hashes are recorded. Source collection and all chess inference remain local except public feed downloads.

## Completed checks

Real scheduled-feed preflight produced a snapshot, prediction and durable commit. Completed Game 5 was replayed for 20 prefixes, averaging about 0.10 seconds per forecast (maximum about 0.64 seconds); every replay prediction was marked non-prospective. These timings cover the measured rehearsal, not a latency guarantee. The unit/integration suite covers hash corruption, duplicate writers, stream frames, wrong players, late/uncommitted predictions, skipped moves, restarts, corrections and bundle mismatch.

Outputs currently contain preflight/rehearsal only. No live score is claimed before Game 6 happens. Scheduled automation IDs: `start-game-6-live-chess-validation` and `review-game-6-live-validation-results`.

## Completed full-game retrospective validation

Games 4 and 5 (November 28 and 29) were subsequently replayed in full with unchanged profiles/shared weights and historical form reconstructed strictly before each target date. All 160 player moves were scored as retrospective only. Combined top-1: engine52.5%, hybrid55.0%, personal55.0%; hybrid log loss1.324 vs engine1.687. Game4 personal46.3% vs engine58.2%; Game5 personal61.3% vs engine48.4%. Personalization does not improve aggregate top-1 over hybrid in these two games.

Reusable command from research/:
```sh
.venv/bin/python -m human_chess replay-validation data/live-2026-11-30/frozen-final data/live-2026-11-30/game4.pgn --as-of 2026-11-28 --history data/six-month-pilot/normalized/games.jsonl --out data/live-2026-11-30/new-game4-validation
```

The optional after-first-eight-full-moves slice is exploratory, not a newly chosen primary live metric. Historical replay scores must not be presented as prospective evidence. Tomorrow's frozen bundle was not retuned using these replay results.

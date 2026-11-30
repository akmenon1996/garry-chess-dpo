# Game 6 hosted validation

The November 30, 2026 test promotes the already-benchmarked DSC-150M CPU policy
to primary. The previous engine, human, hybrid and personal/clock/form models
remain simultaneous comparators. No blending, fitting or calibration is added.
This supersedes the earlier plan to keep the hybrid primary. WDL remains the
separate legacy diagnostic; the primary designation applies to next-move prediction.

The portable frozen bundle is acquired from the fingerprinted GitHub release
listed in `configs/game6-hosted.json`. It contains our small trained comparator
parameters and configuration, not a raw corpus or upstream neural weights.
Official DSC/Maia checkpoints and the official Linux Stockfish19 executable are
downloaded and fingerprinted separately. The engine build differs from the Mac
build; the shared weights and node budget are unchanged. No personal Mac path or
credential is needed by the hosted job. CPU Torch avoids CUDA downloads.

## Runtime and timing

Workflow: `.github/workflows/game6-hosted.yml`, manually dispatched in `smoke` or
`live` mode. The live job uses the public repository's `game6-start` environment
wait timer, set relative to dispatch so setup begins around13:20UTC/05:20Pacific.
The timer waits on GitHub rather than occupying the user's computer or a runner.
The game starts14:00UTC/06:00Pacific. Runner allocation can still be delayed.

GitHub-hosted jobs have a six-hour limit. The first recorder runs19000seconds,
leaving time for setup/cleanup under a350minute job cap. If no final result has
arrived, a continuation job restores the same hash-chained ledger and frozen
bundle. All recording ends by23:00UTC/15:00Pacific. A handoff can miss moves;
coverage gaps and late forecasts remain excluded/countable. The site distinguishes
a handoff, delayed heartbeat and final completion. No annual cron is installed.

The ledger is saved as GitHub artifacts and, during live operation, in private
authenticated R2 checkpoints. Continuation prefers the newest verified checkpoint,
checks its digest and complete hash chain, and rejects a different bundle. Each
recording session has its own clock domain; forecasts cannot qualify across
restart gaps. Public snapshots are a deliberately whitelisted projection of the
ledger, with no credentials/local source paths. Uncommitted and stale next-move
forecasts are hidden. The public API stores immutable forecast audit objects.

## Dashboard publishing

`CHESS_SITE_URL` points to the public dashboard. `CHESS_PUBLISH_TOKEN` is a GitHub
Actions secret; its matching `PUBLISH_TOKEN` is a hosted Site runtime secret.
Credentials are never committed, printed or included in artifacts. Website reads
are public; writes and raw checkpoint reads require the publisher credential.
Preflight writes use separate storage and cannot count as prospective scores.

`python -m human_chess.hosted configs/game6-hosted.json setup` verifies the portable
runtime. `run --mode preflight --seconds45` exercises the actual Game6 stream and
authenticated public publishing without claiming live accuracy. The workflow
wraps these commands. A five-second uploader heartbeat updates the public page;
inference and source collection remain independent of network publishing.

## Evidence and limitations

The existing464decision comparison is developmental evidence, not a new final
test. Only predictions durably committed before their target first appears on
the same public-feed recording session count. This is not physical-board timing.
One game does not prove general superiority. Exact DSC training-manifest audit
remains unavailable; source temporal-boundary evidence is preserved in the benchmark.

GitHub reference: https://docs.github.com/en/actions/reference/limits
Environment timers: https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments
Artifacts: https://docs.github.com/en/actions/tutorials/store-and-share-data

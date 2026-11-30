# Commentary and multi-game archive

The hosted Linux runner starts a pinned Qwen3.5-0.8B Q4 model with llama.cpp on loopback, one CPU thread, before the recorder. A separate bounded worker processes the latest committed position. The immediate chess forecast is never held waiting for commentary. Startup or inference failure leaves verified position facts available.

The model receives the current position, up to 16 known moves, candidate probabilities, prior-cutoff player/form metadata and verified board/engine facts. It returns evidence IDs under a JSON schema. Only supplied sentences corresponding to valid IDs can reach the UI. Arbitrary language-model claims are discarded. Dropdowns distinguish verified position facts from AI-selected commentary; neither claims access to the chess policy's internal reasoning. Stale output is discarded, and accepted output receives its own ledger commitment.

MongoDB collections keep documents small and evaluations immutable:

| Collection | Contents |
|---|---|
| games | Stable game identity, players, schedule, separate live/preflight state |
| runs | Recording sessions, frozen bundle fingerprint, code hashes and source |
| positions | Game/history-specific key, FEN, known prefix, shared board key for transpositions |
| evaluations | Full legal-move probability distributions, outcome baseline, engine analyses and conditional rollouts; separate documents per model/run/version |
| commentary | Evidence pool, selected facts, model identity, context hash and usage |
| ledger_events | Complete original hash-chained events |
| scores | Recomputed results and coverage, separated by recording mode/archive |

Two evaluations of the same position receive distinct IDs when their run/model or commitment differs. A board key permits cross-game queries while the history-specific position key preserves the context needed by history-aware policies. Preflight cannot overwrite live state or claim prospective scores. Use CHESS_GAME_ID for another match namespace; choose a corresponding frozen bundle/source rather than changing an active match's identity.

The public Cloudflare Site continues reading sanitized R2 projections. MongoDB archival failures retry with backoff after public state is saved; they do not stop recording. Durable R2 checkpoints retain the events needed for later backfill. This is a searchable archive, not a new prerequisite for live forecasting.

# Credentials and access

- Store MONGODB_URI only as a GitHub Actions repository/environment secret; use MONGODB_DATABASE=human_chess as non-secret configuration.
- Use a cluster-scoped readWrite user restricted to human_chess. Keep Atlas administration separate from the ingestion user.
- Require Atlas SRV/TLS, certificate and hostname verification, majority writes and bounded connection timeouts. Never disable certificate checks.
- Keep the LLM server bound to 127.0.0.1. It receives neither the database URI nor the publisher secret.
- Never print connection strings, database passwords, driver error messages or environment dumps. Logs contain safe error class names only.
- Restrict Atlas network access to the runner's egress IP. Standard hosted runners change IP; automate temporary IP access entries using a project-scoped Atlas service account before enabling uninterrupted Atlas ingestion. Avoid opening all IP addresses as a workaround.
- Rotate ingestion access by creating a replacement restricted user, updating the GitHub secret through secure input, validating a hosted smoke, then revoking the old user. Refresh the waiting workflow snapshot after code/address changes. No secrets belong in source, artifacts, browser bundles or shared memory.

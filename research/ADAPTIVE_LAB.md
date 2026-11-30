# Adaptive human lab

The frozen DSC-150M forecast remains the primary. `adaptive-persona` and
`human-persona` are explicitly experimental comparators, committed with the same
pre-move forecast. They do not rewrite a forecast after the answer appears.

`persona.py` builds source-linked games, opening branches by colour, opponents,
tournaments and observed non-opening move tendencies. Model context uses only
games strictly earlier than the decision date; unknown controls and unfinished,
illegal or duplicate games are excluded. Missing history falls back to the shared
model. Familiarity describes the available sample, not private preparation.

`phase.py` specifies an engine-weight prior which is larger in an early, familiar
move order and decays with game progress. `adaptive.py` learns a regularized gate
and a human-policy residual from repertoire, historical move tendencies and
predecision clocks. Sparse players shrink toward shared weights. All legal moves
remain eligible. Mixture weights are not calibrated confidence.

`adaptive_study.py CONFIG prepare` computes prefix-only DSC probabilities and
100k-node all-legal engine scores; `train` fits on earlier games, selects on
validation games and reports later games. The first study contains 1,200 decisions
from 75 classical games: 42 training, 22 validation, 11 later test games. Test176:
DSC top1=63.07%, NLL1.1836; adaptive top1=63.07%, NLL1.2300. This does not justify
promotion. The simple phase prior scores63.64% but NLL1.2606. Previously explored
source coverage and small samples make these development results, not untouched
prospective certification. The report publishes ablations and game-bootstrap
uncertainty; test moves never fit the weights.

`external_benchmark.py` audits pinned Toby2 Standard and Allie2.1 on exactly the
same later decisions. Code/weights/input hashes, full-legal probabilities, latency
and memory are retained. Toby Standard includes its documented Stockfish-based
correction; it is not Toby Accurate. Unknown external training overlap is labelled.
The `human-challengers.yml` workflow uses isolated CPU jobs, no live credentials.
Allie checks memory/disk before loading. Failures are recorded rather than silently
substituting models. No paid GPU service is configured.

`progressive.py` runs a separate one-thread Stockfish process. It publishes quick
then deeper stages (1M/1s,5M/3s,20M/8s,60M/20s maxima). New positions preempt an old
search; historical jobs resume when current analysis finishes. There are at most
256 queued positions. Each stage has an independent durable analysis event and
commit marker. The site preserves search history and labels analysis finishing
after public-feed reveal. Budgets are ceilings, not attained depth or a guarantee
of a theoretical best move. Forecast probabilities stay fixed.

Every analysis version remains in the private checkpoint and MongoDB evaluations;
public state exposes the latest merged analysis and bounded search history.
Model rollouts remain separate from engine continuation lines. Optional analysis,
personal context and commentary failures must not suppress the primary forecast.

Data: https://database.lichess.org/#broadcasts (CC-BY-SA4.0). Derived context assets
retain attribution. Original model licences remain separate; see the pinned
upstream cards and the external benchmark configuration. No neural weights or raw
game corpus are committed to Git.

The completed challenger diagnostic on the same176laterdecisions gave Toby2Standard
61.36%top1/92.05%top3/NLL1.1303 and Allie2.1 58.52%/84.09%/1.2537.
DSC was63.07%/86.36%/1.1836. Small samples, unknown external training overlap
and different available conditioning prevent a promotion claim. Toby knows the
classical cadence and OTB venue; Allie receives unknown control/clocks and no venue
flag. Allie ran native int8 CPU, not a text LLM; peakRSS~9.65GiB and p50~78ms
include per-position prefix reconstruction, not the model-card cached-token setup.

Exact-move-order familiarity is indexed through ply40 only. Beyond that range it
is marked unavailable, not a claimed zero. Player snapshots and references are
versioned in MongoDB player_profiles and player_context_snapshots with the artifact
SHA; they remain separate from scored live-game history.

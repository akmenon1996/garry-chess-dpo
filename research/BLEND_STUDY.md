# DSC-150M and Stockfish blend

Game 7's hosted study commits the equal-weight blend and the individual forecasts
before the public feed reveals a move. DSC-150M is the primary comparator.
The Game 7 bundle derives from the verified Game 6 artifacts and has its own
identity, ledger, feed and standings snapshot. It records the official pregame
4–2 score and the eight scheduled classical games left, including Game 7.
Standings are retained in the public projection and archive for analysis. The
live blend uses the two models' move probabilities.

## Reproduce the historical comparison

Run from `research/` using the independent research environment.
Download `challenger-corpus.json` and `source.json` from the adaptive lab release.
Build a JSON map of corpus game IDs to event IDs from each game's BroadcastURL
in the source manifest. The two event IDs are `atyrau-open-2026-masters`
and `amsterdam-chess-open-2026-group-a`.

```sh
python -m human_chess.blend_study challenger-corpus.json events.json \
  --test-event amsterdam-chess-open-2026-group-a --standings standings.json
```

The optional standings JSON maps game IDs to `kind` (`match` or `table`),
`scores` keyed by player ID, `rounds_remaining` including the current round,
`as_of`, `scheduled_start`, and `source`. Use ISO timestamps with offsets.
For the October comparison use Atyrau's ranking through Round 8 and Amsterdam's
rankings through Rounds 3, 4 and 5, paired by player identity and round.
The pregame cutoff is the scheduled round start. For reconstructed snapshots,
an `as_of` one second before that start represents the cutoff for preceding-round
results. It does not attest when the page was published. The Amsterdam Round 1
PGN date differs from the official schedule, so Round 1 is included in the
forecast comparison and excluded from the standings ablation.

The training event is Atyrau (112 decisions from seven games) and the held-out
event is Amsterdam (64 decisions from four games). The gate uses the human
probability gap, the engine score gap, the pre-move clock and its availability,
and ply. The standings ablation adds signed and absolute score margin divided
by scheduled rounds remaining. The two gates use identical eligible decisions.

| Amsterdam holdout | Top one | Top three | Log loss |
| --- | ---: | ---: | ---: |
| DSC-150M | 48.4% | 84.4% | 1.346 |
| Stockfish | 34.4% | 70.3% | 2.134 |
| Fixed 50/50 blend | 50.0% | 87.5% | 1.490 |
| Position and clock gate | 46.9% | 87.5% | 1.357 |

On the 48 Amsterdam decisions with verified standings, both gates scored 23/48
top one and 43/48 top three. Log loss was 1.26715 without standings and 1.26739
with standings. Swiss table pressure is distinct from head-to-head match
pressure. This split has no eligible historical head-to-head test.
The October corpus provides a small development holdout. Prospective scoring
of the Game 7 variants begins only in the live recording session.

Sources: [October forecast corpus](https://github.com/akmenon1996/garry-chess-dpo/releases/tag/adaptive-lab-2026-11-30),
[Atyrau Round 8](https://s1.chess-results.com/tnr1483107.aspx?art=1&rd=8&lan=1),
[Amsterdam organizer standings](https://aco.toernooien.swissgambit.live/2026/standing/A/),
[Amsterdam schedule](https://mychess.events/event/amsterdam-chess-open-2026/),
[FIDE match schedule](https://worldchampionship.fide.com/schedule).

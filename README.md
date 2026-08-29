# GarryChess-DPO

### Preference-Optimized Policies for Realistic Grandmaster Chess

**Accepted to the IEEE Conference on Games (CoG) — selected for oral presentation.**

---

# Overview

GarryChess-DPO is a research project exploring whether Direct Preference Optimization (DPO) can be used to learn fine-grained individual Grandmaster playing styles from historical chess games while preserving stability, human-likeness, and tactical soundness.

Starting from Maia-2, a neural policy calibrated to human play around the ~2000 Elo level (when parameterized with the highest Elo band), we apply preference-based learning using pairwise move preferences extracted from Grandmaster games.

Rather than optimizing for engine strength, the objective is to:

> Systematically prefer the moves a specific Grandmaster would choose over plausible alternatives while remaining close to a human-calibrated base policy.

A central theme of this work is human-centered chess AI. The goal is not to surpass modern engines, but to understand and preserve *how elite humans play*.

We also study how preference-optimized policies interact with shallow engine search at inference time, revealing a clear tradeoff between tactical strength and stylistic fidelity.

---

# Research Questions

This project investigates several questions:

* Can Direct Preference Optimization capture the distinctive styles of individual Grandmasters from game data?
* How does DPO compare to negative log-likelihood (NLL) and pairwise NLL for stylistic alignment?
* Can stylistic fidelity be improved using DPO with preference reweighting inspired by prospect-theoretic optimization (KTO)?
* Do learned stylistic preferences persist when combined with engine-based tactical filtering?
* How does increasing search depth affect the balance between playing strength and human-likeness?
* At what point does human-style play collapse under strong tactical pressure?
* Can stylistic fidelity be learned rather than heuristically specified?
* Can preference learning move beyond pairwise comparisons and incorporate partial preference orderings?

---

# Core Contributions

## Preference-Based Grandmaster Style Learning

We reframe Grandmaster imitation as a preference learning problem.

For each position:

* the Grandmaster’s move is treated as the preferred action
* alternative legal moves form rejected actions

The policy is optimized via Direct Preference Optimization (DPO) to increase the likelihood of preferred moves while constraining divergence from the base Maia-2 policy.

To our knowledge, this represents one of the first applications of DPO to a structured board-game domain with discrete legal action constraints.

---

## Objective Ablations

We compare six training objectives against the Maia-2 base policy:

* Supervised fine-tuning (NLL) — next-move prediction
* Pairwise logistic ranking
* Direct Preference Optimization (DPO), swept over β
* NLL + λ·DPO
* NLL + λ·DPO with style-reweighted preferences (v1: current move and board)
* NLL + λ·DPO with style-reweighted preferences (v2: ±5-ply board window)

All models share identical datasets, initialization, and evaluation protocols.
Reweighting uses a nonnegative weight `w = exp(-style_score / τ)` on each preference
pair, so stylistically mismatched pairs exert greater influence on the DPO term.

### Key Findings

Means over the nine grandmasters, computed across player-level means (Table I of the
paper):

| Objective | P(chosen) | MRR | LogP gap | KL vs Maia-2 | Entropy | CP gap |
| --- | --- | --- | --- | --- | --- | --- |
| Maia-2 | 31% | 0.59 | 1.81 | 0.00 | 1.49 | 421 |
| NLL | 32% | 0.61 | 1.92 | 0.18 | 1.55 | 410 |
| Pairwise ranking | 29% | 0.60 | 1.68 | 0.16 | 1.55 | 408 |
| DPO (β=0.6) | 36% | 0.59 | 3.53 | 0.23 | 0.88 | 404 |
| NLL + DPO | 32% | 0.61 | 2.04 | 0.17 | 1.45 | 407 |
| NLL + reweighted v1 | 32% | 0.61 | 2.00 | 0.17 | 1.47 | 413 |
| NLL + reweighted v2 | 33% | 0.61 | 2.16 | 0.16 | 1.41 | 417 |

* Plain DPO buys separation at the cost of distribution collapse. It raises P(chosen)
  from 31% to 36% and nearly doubles the log-probability gap (1.81 → 3.53), but entropy
  drops from 1.49 to 0.88, MRR falls back to the Maia-2 level (0.59), and it drifts
  furthest from the base policy (KL 0.23).
* Adding the supervised term restores diversity. NLL + DPO keeps MRR at 0.61 and entropy
  at 1.45 while still improving separation over NLL alone.
* Style reweighting is what balances separation against top-1 likelihood. Reweighted v2
  reaches the best overall trade-off: it ties the highest MRR (0.61), improves P(chosen)
  to 33%, widens the log-probability gap to 2.16, and does so at the *lowest* KL from
  Maia-2 (0.16) with entropy nearest the base policy (1.41).
* It is also the most human-like in engine terms. Reweighted v2 has the largest centipawn
  gap to Stockfish among the fine-tuned models (417), meaning it deviates from
  engine-optimal play more than the alternatives while still improving imitation metrics.
* Richer style signal helps: v2 (±5-ply context) beats v1 (single move and board) on every
  core metric, so even modest improvements to the heuristic pay off.

Main takeaway: the best formulation is not plain DPO. Style-aware reweighted mixed
objectives recover grandmaster-specific behavior most faithfully, and NLL + reweighted v2
gives the best balance of move-selection accuracy, opening-style fidelity, ranking
quality, and human-like deviation from engine-optimal play.

---

## Quantitative Human-Likeness Evaluation

Models are evaluated on held-out Grandmaster positions (~20% of data) stratified by game phase.

Metrics include:

* Top-1 accuracy on the Grandmaster move
* Mean log-probability gap (chosen vs rejected)
* KL divergence from the base Maia-2 policy
* Phase-specific behavior statistics

  * opening
  * middlegame
  * endgame
* Opening fingerprint similarity (ECO families)
* Tactical volatility and sacrifice propensity proxies

These metrics collectively measure stylistic fidelity, not just prediction accuracy.

---

## Inference-Time Tactical Filtering

Because Maia-2 operates below Grandmaster strength, we investigate whether tactical quality can be improved without erasing learned style.

At inference time:

1. Stockfish generates candidate moves via MultiPV.
2. Clear blunders are removed using a centipawn-gap threshold relative to the best engine move.
3. The learned policy re-ranks the remaining candidates according to stylistic preference.

Importantly:

> Stockfish is never used during training.

It only acts as a tactical constraint during evaluation.

---

## Strength vs Human-Likeness Tradeoff (follow-up work)

Beyond the paper, we run a systematic search-depth sweep, with depth 16 held out as the
reference engine rather than as a swept condition:

```
Search depth ∈ {2, 4, 6, 8, 10, 12}      reference: depth 16
```

For each depth we measure engine-based Elo estimates and all human-likeness metrics,
tracing a Pareto frontier: deeper search buys tactical strength and costs stylistic
fidelity. This is the depth ablation in `final_experiments_for_paper/experiment3/`; its
results are not part of the CoG paper.

---

# Experiments

Two numbering schemes exist and they do not line up. The paper's Experiments 1-3 are the
three objective studies, and all of them live inside the repository's `experiment1/`
directory. The repository's `experiment2_style_model/` and `experiment3/` are follow-up
work that is not in the paper.

## The paper's experiments (all under `final_experiments_for_paper/experiment1/`)

| Paper | Study | Sweep |
| --- | --- | --- |
| Experiment 1 | Effect of DPO β on grandmaster-style fidelity | β ∈ {0.02, 0.05, 0.10, 0.20, 0.40, 0.60} |
| Experiment 2 | Mixing NLL with vanilla DPO | β = 0.6, λ ∈ {0.1, 0.2, 0.4} |
| Experiment 3 | Style-reweighted preference optimization (v1 and v2) | β = 0.6, λ ∈ {0.1, 0.2, 0.4}, τ ∈ {0.25, 0.75, 1.25} |

Baselines throughout: Maia-2, NLL, and pairwise ranking. Figures follow the paper's
numbering under `experiment1/paper_figures/experiment{1,2,3}/`.

Evaluation covers nine grandmasters — Carlsen, Caruana, Wei, Vincent, Nakamura, Gukesh,
Giri, Firouzja, Praggnanandhaa — with 500 curated games each (400 train / 100 validation),
stratified 60% blitz, 30% rapid, 10% classical. Metrics: P(chosen), MRR, log-probability
gap, KL from Maia-2, policy entropy, opening first-move distributions, and mean centipawn
gap to Stockfish at MultiPV 10 / depth 10.

## Follow-up work (not in the paper)

* `experiment2_style_model/` — replaces the hand-specified style heuristic with a learned
  style embedding trained contrastively over TWIC games, then retrains per-GM policies
  (style v3) whose DPO reweighting is driven by that model.
* `experiment3/` — the search-depth ablation described above.

## Strength estimation (supporting tooling)

Playing strength is estimated with a local engine-vs-engine harness
(`src/grandmaster_dpo/eval/single_gm/strength_estimator.py` and the fixed-compute
gauntlet): fixed time controls, color swapping, Elo confidence intervals. Optional
evaluation uses the Lichess Bot API.

---

# Project Goals

Rather than pushing chess AI beyond human limits, GarryChess-DPO focuses on:

* faithfully modeling elite human decision-making
* preserving stylistic diversity
* enabling interpretability and historical analysis
* supporting pedagogical chess AI

All fine-tuned models and evaluation code are released publicly to enable further research.

---

# Repository Structure

```
garrychess-dpo/
├── src/grandmaster_dpo/
│   ├── data_processing/           # PGN cleaning, splits, DPO pair curation
│   ├── train/                     # NLL, pairwise-NLL, DPO and style-reweighted training
│   ├── eval/                      # Style metrics, Stockfish-filtered eval harness
│   ├── graphs/                    # Paper figure generation
│   └── website/                   # Adjacent work (see below), not part of the paper
├── final_experiments_for_paper/   # The paper: datasets, experiment outputs, figures
│   ├── experiment1/               # Grandmaster-likeness evaluation
│   ├── experiment2_style_model/   # Learned style-embedding model
│   └── experiment3/               # Search-depth ablation
├── maia2_models/                  # Base Maia-2 checkpoints (if required)
├── LICENSE                        # Apache 2.0 (code only)
├── NOTICE                         # Model artifact licensing notes
├── CITATION.cff                   # Citation metadata
└── README.md
```

---

# Reproducibility

The repository includes:

* PGN scraping and preprocessing pipelines
* NLL and DPO training scripts
* evaluation harnesses for style metrics
* Elo estimation scripts
* inference-time search wrappers

Exact experiment commands are documented per experiment, indexed from:

[final_experiments_for_paper/README.md](final_experiments_for_paper/README.md)

Source PGNs are not redistributed (the TWIC data was purchased). Everything downstream
of them is reproducible from those guides. Trained checkpoints, eval results and paper
figures are committed; large regenerable intermediates — Stockfish caches, archived eval
trees, figure rasters — are not, and each is rebuilt by a documented command. The
experiment index lists exactly which is which.

Some experimental components are still under active development.

---

# Example Game

The Carlsen-style policy as Black against Lichess AI level 8, drawn in casual blitz:
[lichess.org/ytgQOLw9](https://lichess.org/ytgQOLw9)

<details>
<summary>Opening moves (click to expand)</summary>

```pgn
[Event "casual blitz game"]
[Site "https://lichess.org/ytgQOLw9"]
[Date "2026.02.23"]
[White "lichess AI level 8"]
[Black "magnuscarlsenstyles"]
[Result "1/2-1/2"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d4 exd4 6. e5 d5
7. Bb5 Ne4 8. cxd4 Bb6 9. O-O O-O 10. Nc3 Bg4 11. Be3 f5
```

Abridged; follow the link above for the full game.

</details>

---

# Adjacent Work

Work built on top of these models, outside the scope of the paper:

- [garrychess.ai](https://www.garrychess.ai) — a web app for playing the trained
  policies. Service code is under `src/grandmaster_dpo/website/`.
- Lichess bots —
  [magnuscarlsenstyles](https://lichess.org/@/magnuscarlsenstyles),
  [firouzjastyles](https://lichess.org/@/firouzjastyles),
  [praggstyle](https://lichess.org/@/praggstyle).
  Ratings fluctuate: the bots are periodically updated and often play other bots.
- Puzzle and course mining — datasets and miners that use the style policies to
  score positions, under `src/grandmaster_dpo/data_processing/scenarios/`.

None of this feeds the paper results, and none of it is required to reproduce them.

# Licensing

Code
Apache License 2.0

Model weights
Released separately under different licensing terms.

See `LICENSE` and `NOTICE`.

---

# References

Key references used in this project:

Human chess modeling

* Maia: Human-Like Neural Network Chess Engines
  [https://arxiv.org/abs/2006.01855](https://arxiv.org/abs/2006.01855)

* Maia-2: A Unified Model for Human-AI Alignment in Chess
  [https://arxiv.org/abs/2409.20553](https://arxiv.org/abs/2409.20553)

* Learning Personalized Models of Human Behavior in Chess
  [https://arxiv.org/abs/2008.10086](https://arxiv.org/abs/2008.10086)

* Modeling Strong and Human-Like Gameplay with KL-Regularized Search
  [https://arxiv.org/abs/2112.07544](https://arxiv.org/abs/2112.07544)

---

Preference learning

* Direct Preference Optimization: Your Language Model Is Secretly a Reward Model
  [https://arxiv.org/abs/2305.18290](https://arxiv.org/abs/2305.18290)

* Learning from Human Preferences
  [https://arxiv.org/abs/1706.03741](https://arxiv.org/abs/1706.03741)

* Model Alignment as Prospect Theoretic Optimization (KTO)
  [https://arxiv.org/abs/2402.01306](https://arxiv.org/abs/2402.01306)

---

Chess AI

* Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm (AlphaZero)
  [https://arxiv.org/abs/1712.01815](https://arxiv.org/abs/1712.01815)

* DeepChess: End-to-End Deep Neural Network for Chess
  [https://arxiv.org/abs/1711.09667](https://arxiv.org/abs/1711.09667)

* KnightCap: TDLeaf(λ) learning for chess evaluation

* Leela Chess Zero
  [https://lczero.org](https://lczero.org)

* Stockfish Engine Documentation
  [https://official-stockfish.github.io/docs/](https://official-stockfish.github.io/docs/)

---

# Status

Active research project.

The initial paper was accepted to the IEEE Conference on Games (CoG) and selected for
oral presentation. It covers the experiment 1 style experiments.

Follow-up work is ongoing: the learned style-fidelity model (experiment 2), the
search-depth ablation (experiment 3), and styleometry.

---

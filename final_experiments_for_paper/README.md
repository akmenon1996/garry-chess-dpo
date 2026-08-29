# Paper Experiments

Everything behind the IEEE CoG paper (accepted, oral presentation) lives here. Each
experiment directory carries its own reproducibility guide with the exact commands that
were run:

| Directory | Experiment | Guide |
| --- | --- | --- |
| `experiment1/` | Objective ablations — NLL, pairwise ranking, DPO, and the style-reweighted v1/v2 mixed objectives. This is the entire CoG paper. | [experiment1/README.md](experiment1/README.md) |
| `experiment2_style_model/` | Learned style-embedding model (TWIC), and the per-GM style-v3 policies trained against it | [experiment2_style_model/README.md](experiment2_style_model/README.md) |
| `experiment3/` | Search-depth ablation — how stylistic fidelity decays under increasing Stockfish filtering | [experiment3/README.md](experiment3/README.md) |

Careful with numbering: the paper's Experiments 1-3 (the beta sweep, NLL+DPO mixing, and
style reweighting) are all inside `experiment1/`. The `experiment2_style_model/` and
`experiment3/` directories are follow-up work that is not in the paper -- a learned style
model in place of the heuristic, and the depth study.

## Running the commands

Commands assume the repository root as the working directory and the project installed
into the local virtualenv:

```sh
pip install -e .
export STOCKFISH_PATH=/opt/homebrew/bin/stockfish   # or your platform's binary
```

Scripts are invoked by path (`python ./src/grandmaster_dpo/...`) rather than as modules.
Where a script takes `--sf_path`, pass your Stockfish binary explicitly.

## What is committed, and what you regenerate

Source PGNs are not redistributed — the TWIC data was purchased and licensing does
not permit it. Everything downstream of the PGNs is reproducible from the guides above.

Committed:

- trained policy checkpoints (`*.pt`, via Git LFS) and the curated DPO pair datasets
- eval result JSON / CSV summaries and per-row metrics
- paper figures (PDF, and PNG for experiments 1 and 2)

Not committed, regenerable from the documented commands:

| Path | Why | Rebuilt by |
| --- | --- | --- |
| `experiment3/sf_cache/` | ~600 MB of raw Stockfish MultiPV output | `eval_all_types_in_one.py` (auto-builds any missing cache) |
| `experiment3/depth_study_validation_results/*.tar.zst` | ~9.5 GB of archived per-GM eval trees | `eval_all_types_in_one.py`; unpack with `tar --use-compress-program=unzstd -xf <gm>.tar.zst` |
| `experiment3/paper_plots_depth_study/*.png` | 600-dpi rasters of committed PDFs | `generate_experiment3_paper_plots.py` |
| `experiment2_style_model/eval_outputs/**/embeddings_and_meta.npz*` | style-embedding eval tensors | `eval_style_embedding_model.py` |
| `experiment2_style_model/pairs_*`, `splits/`, `flattened_style_jsonl/` | intermediate pair/split datasets | the experiment 2 data-generation commands |

Several large generated datasets are stored zstd-compressed on disk. The pipeline
readers decompress transparently — see the "On-disk compression" sections in the
experiment 2 and experiment 3 guides.

# Experiment 3 -- Depth Ablation

Reproducibility guide for the search-depth sweep: how far a preference-optimized
policy's stylistic fidelity survives increasing Stockfish filtering strength.

## Stockfish caches

Every eval reads two caches per `(gm, depth, multipv)`:

- an inference cache at the requested depth, over the full split, and
- a reference cache at depth 16, capped to 500 rows (depth 16+ is expensive).

`eval_all_types_in_one.py` builds whichever of these is missing before it starts
evaluating, including the depth-16 reference, so a single invocation is
self-sufficient on a fresh clone. Existing caches are detected and reused.

The caches live in `sf_cache/` and are not committed (~600 MB); they are
regenerable from the commands below. Cache filenames are temperature-independent
on purpose -- they hold raw MultiPV engine output, and Gibbs resampling is applied
downstream at eval time -- so a `--temperature 0.25` run reuses the same cache a
`--temperature 1.00` run built.

Building the caches is the expensive part of this experiment. Budget accordingly
before launching the full sweep.

## Evals
To run the stockfish studies, run 

```sh
python ./src/grandmaster_dpo/eval/single_gm/stockfish_tree_search/eval_all_types_in_one.py --gm_name carlsen --split val --sf_depth 5 --sf_tops 10
```

```sh
for gm in carlsen nakamura firouzja caruana wei vincent giri gukesh praggnanandhaa; do python ./src/grandmaster_dpo/eval/single_gm/stockfish_tree_search/eval_all_types_in_one.py --gm_name $gm --split val --sf_depth 10,8,6,4,2 --sf_tops 10; done
```

```sh
for gm in carlsen nakamura firouzja caruana wei vincent giri gukesh praggnanandhaa; do python ./src/grandmaster_dpo/eval/single_gm/stockfish_tree_search/eval_all_types_in_one.py --gm_name $gm --split val --sf_depth 12 --sf_tops 10; done
```

```sh
for gm in carlsen nakamura firouzja caruana wei vincent giri gukesh praggnanandhaa; do python ./src/grandmaster_dpo/eval/single_gm/stockfish_tree_search/eval_all_types_in_one.py --gm_name $gm --split val --sf_depth 14 --sf_tops 10; done
```

Depth 16 is the reference engine and is capped at 500 rows. It is now built
automatically by any of the runs above, so this command is only needed to
generate the reference cache on its own:
```sh
for gm in carlsen nakamura firouzja caruana wei vincent giri gukesh praggnanandhaa; do python ./src/grandmaster_dpo/eval/single_gm/stockfish_tree_search/eval_all_types_in_one.py --gm_name $gm --split val --sf_depth 16 --sf_tops 10; done
```

The runs above were originally canceled once the Stockfish caches existed, then the
full sweep below was run end-to-end against those caches.

Note on run names: the published results include 30 directories whose tags carry no
`_t<temperature>` suffix (e.g. `dpo_w_sf_depth_10_pv_10_cp_w_60_True`). Those predate
the `--temperature` flag and are the gibbs / temperature 1.0 cells. Re-running the
sweep today produces the equivalent `..._True_t1.00` directories instead. The numbers
match; only the directory name differs.
```sh
for gm in carlsen nakamura firouzja caruana wei vincent giri gukesh praggnanandhaa; do
  echo "Running $gm..."

  if ! python ./src/grandmaster_dpo/eval/single_gm/stockfish_tree_search/eval_all_types_in_one.py \
    --gm_name $gm --split val --sf_depth 2,4,6,8,10,12 --sf_tops 10; then

    echo "❌ Failed: $gm" >> failed_gms.txt
  else
    echo "✅ Success: $gm"
  fi
done

for gm in carlsen nakamura firouzja caruana wei vincent giri gukesh praggnanandhaa; do
  echo "Running $gm..."

  if ! python ./src/grandmaster_dpo/eval/single_gm/stockfish_tree_search/eval_all_types_in_one.py \
    --gm_name $gm --split val --sf_depth 2,4,6,8,10,12 --sf_tops 10 --use_gibbs --temperature 1.00; then

    echo "❌ Failed: $gm" >> failed_gms.txt
  else
    echo "✅ Success: $gm"
  fi
done

for gm in carlsen nakamura firouzja caruana wei vincent giri gukesh praggnanandhaa; do
  echo "Running $gm..."

  if ! python ./src/grandmaster_dpo/eval/single_gm/stockfish_tree_search/eval_all_types_in_one.py \
    --gm_name $gm --split val --sf_depth 2,4,6,8,10,12 --sf_tops 10 --use_gibbs --temperature 0.25; then

    echo "❌ Failed: $gm" >> failed_gms.txt
  else
    echo "✅ Success: $gm"
  fi
done

for gm in carlsen nakamura firouzja caruana wei vincent giri gukesh praggnanandhaa; do
  echo "Running $gm..."

  if ! python ./src/grandmaster_dpo/eval/single_gm/stockfish_tree_search/eval_all_types_in_one.py \
    --gm_name $gm --split val --sf_depth 2,4,6,8,10,12 --sf_tops 10 --use_gibbs --temperature 0.50; then

    echo "❌ Failed: $gm" >> failed_gms.txt
  else
    echo "✅ Success: $gm"
  fi
done

for gm in carlsen nakamura firouzja caruana wei vincent giri gukesh praggnanandhaa; do
  echo "Running $gm..."

  if ! python ./src/grandmaster_dpo/eval/single_gm/stockfish_tree_search/eval_all_types_in_one.py \
    --gm_name $gm --split val --sf_depth 2,4,6,8,10,12 --sf_tops 10 --use_gibbs --temperature 0.75; then

    echo "❌ Failed: $gm" >> failed_gms.txt
  else
    echo "✅ Success: $gm"
  fi
done

for gm in carlsen nakamura firouzja caruana wei vincent giri gukesh praggnanandhaa; do
  echo "Running $gm..."

  if ! python ./src/grandmaster_dpo/eval/single_gm/stockfish_tree_search/eval_all_types_in_one.py \
    --gm_name $gm --split val --sf_depth 2,4,6,8,10,12 --sf_tops 10 --use_gibbs --temperature 1.50; then

    echo "❌ Failed: $gm" >> failed_gms.txt
  else
    echo "✅ Success: $gm"
  fi
done
```

There's a slight naming inconsistency for the sf_cache. In particular, restrict cp window is redundant and the files produced are agnostic of it to support more downstream consumers (Eval runners)


## Graphs

```sh
python src/grandmaster_dpo/graphs/single_gm/generate_experiment3_paper_plots.py \
--eval-root final_experiments_for_paper/experiment3/depth_study_validation_results \
--out-dir final_experiments_for_paper/experiment3/paper_plots_depth_study
```

This writes the figures as both PDF and 600-dpi PNG plus four CSV exports. Only the
PDFs and CSVs are committed; the PNGs are gitignored and re-rendered by this command.

`--depth0-eval-root` optionally adds a depth-0 (no Stockfish) baseline column from the
experiment1 eval tree. It is off by default because the published CoG figures are
depth >= 2 only, and because there is no depth-0 style-v3 eval under experiment1 --
see the `DEPTH0_METHOD_KEYS` comment in the plot script before enabling it.

### Coverage caveat

The committed run table is not uniform across grandmasters: seven GMs have the full
180 runs, `gukesh` has 60 and `praggnanandhaa` has 30. Aggregates over GMs therefore
rest on 8 (or fewer) GMs at some depth / temperature cells; `n_gms` in
`best_family_configs__p_chosen_cond_inference.csv` records the actual count per row.

## On-disk compression (July 2026)

To save disk space, the per-GM eval outputs under `depth_study_validation_results/` are archived
as `<gm>.tar.zst` (zstd -9, ~6x smaller). To restore a GM's results before re-running graphs or
inspecting per-row files:

```sh
cd final_experiments_for_paper/experiment3/depth_study_validation_results
tar --use-compress-program=unzstd -xf carlsen.tar.zst
```
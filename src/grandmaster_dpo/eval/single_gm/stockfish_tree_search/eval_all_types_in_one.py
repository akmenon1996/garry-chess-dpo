# scripts/eval_gm_family.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Optional

from grandmaster_dpo.eval.dataset import SFCachedPairs, merge_inf_sf_and_reference_sf
from grandmaster_dpo.eval.eval_abstractions import (
    build_sf_models_for_gm,
)

from grandmaster_dpo.eval.eval_abstractions import (
    SfConfig,
)

from grandmaster_dpo.eval.stockfish_eval import generate_stockfish_cache
from grandmaster_dpo.utilities.shared_style_emb_model_utils import pick_device

TRAINING_SEED = 5_000
MAX_ROWS_SF_REF = 500 # since stockfish depth 16+ are very expensive to run
REFERENCE_SF_DEPTH = 16
REFERENCE_SF_HASH_MB = 4048

def parse_int_list(s: str):
    try:
        return [int(x) for x in s.split(",")]
    except Exception:
        raise argparse.ArgumentTypeError(f"Expected comma-separated ints, got: {s}")


def sf_cache_path(
    sf_cache_template: str,
    *,
    gm_name: str,
    split: str,
    depth: int,
    multipv_topk: int,
    hash_mb: int,
    uci_elo: Optional[int],
    restrict_cp_window: int,
) -> Path:
    """
    Canonical on-disk location for a Stockfish MultiPV cache.

    The cached rows are raw engine output, so they do not depend on the sampling
    temperature -- Gibbs resampling happens downstream at eval time. The temperature
    is pinned to 1.0 here so that writers and readers always agree on the filename,
    and so a `--temperature 0.25` run reuses the cache a `--temperature 1.00` run built.
    """
    return Path(
        sf_cache_template.format(gm=gm_name)
        + f"{split}_depth_{depth}_multipv_{multipv_topk}_hash_mb_{hash_mb}"
        + f"_uci_elo_{uci_elo}_restrict_cp_window_{restrict_cp_window}_temperature_{1.0}"
    )

def main() -> None:
    # Example: python ./src/grandmaster_dpo/eval/single_gm/stockfish_tree_search/eval_all_types_in_one.py --gm_name carlsen --split val --sf_depth 18 --sf_tops 10 
    ap = argparse.ArgumentParser()
    ap.add_argument("--gm_name", type=str, required=True)
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--maia_type", default="blitz", choices=["blitz", "rapid"])
    ap.add_argument("--batch_size", type=int, default=64)

    # dataset + checkpoints layout (match your repo)
    ap.add_argument("--jsonl_template", default="./final_experiments_for_paper/experiment1/train_val_pgns_twic/{gm}_{split}_dpo.jsonl")
    ap.add_argument("--gm_ckpt_dir_template", default="./final_experiments_for_paper/experiment1/trained_models_twic/{gm}/")
    ap.add_argument("--exp2_gm_ckpt_dir_template", default="./final_experiments_for_paper/experiment2_style_model/trained_models_single_gm_twic/{gm}/")
    ap.add_argument("--out_root", default="./final_experiments_for_paper/experiment3/depth_study_validation_results/{gm}/family_eval_{split}")

    # SF-helper options
    ap.add_argument("--sf_path", default="/opt/homebrew/bin/stockfish")
    ap.add_argument("--sf_depth", type=parse_int_list, default=[5], help="Stockfish depth (human-likeness sweep target).")
    ap.add_argument("--sf_tops", type=parse_int_list, default=[10], help="MultiPV candidates.")
    ap.add_argument("--sf_uci_elo", default="none", help="none or integer (e.g. 1600).")
    ap.add_argument("--sf_cache_template", type=str, default="./final_experiments_for_paper/experiment3/sf_cache/{gm}/")
    ap.add_argument("--restrict_cp_window", type=int, default=60)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--use_gibbs", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--disable_initial_model_types", action="store_true")

    args = ap.parse_args()

    device = pick_device("auto")

    jsonl_path = args.jsonl_template.format(gm=args.gm_name, split=args.split)
    sf_cache_dir = Path(args.sf_cache_template.format(gm=args.gm_name))
    sf_cache_dir.mkdir(parents=True, exist_ok=True)

    sf_cfgs = []
    uci_elo = None if args.sf_uci_elo.lower() in ("none", "null", "full", "max") else int(args.sf_uci_elo)
    for depth in sorted(args.sf_depth, reverse=False):
        for topk in args.sf_tops:
            hash_mb = 4048 if depth == 16 else 128
            use_gibbs = True if depth ==16 else args.use_gibbs # depth = 16 gibbs doesn't matter it's just what was set. Ref stockfish is never sampled
            sf_cfg = SfConfig(
                stockfish_path=args.sf_path,
                depth=depth,
                multipv_topk=topk,
                uci_elo=uci_elo,
                restrict_cp_window=int(args.restrict_cp_window),
                temperature=float(args.temperature),
                sample=bool(args.sample),
                seed=int(args.seed),
                threads=18,
                use_gibbs=use_gibbs,
                hash_mb=hash_mb,
            )
            sf_cfgs.append(sf_cfg)

    # Inference caches: one full-dataset MultiPV cache per requested depth.
    for sf_cfg in sf_cfgs:
        sf_cache_jsonl_path = sf_cache_path(
            args.sf_cache_template,
            gm_name=args.gm_name,
            split=args.split,
            depth=sf_cfg.depth,
            multipv_topk=sf_cfg.multipv_topk,
            hash_mb=sf_cfg.hash_mb,
            uci_elo=sf_cfg.uci_elo,
            restrict_cp_window=sf_cfg.restrict_cp_window,
        )
        if not sf_cache_jsonl_path.exists():
            # Depth 16 is the reference engine and is capped; every other depth is
            # scored over the full split.
            max_rows = MAX_ROWS_SF_REF if sf_cfg.depth == REFERENCE_SF_DEPTH else None
            print(f"Generating sf cache (depth={sf_cfg.depth}) -> {sf_cache_jsonl_path}")
            generate_stockfish_cache(sf_cfg, jsonl_path, sf_cache_jsonl_path, max_rows=max_rows)

    # Reference cache: every eval below merges against depth 16, so build it here if
    # the caller did not ask for depth 16 explicitly.
    for topk in args.sf_tops:
        reference_cache_path = sf_cache_path(
            args.sf_cache_template,
            gm_name=args.gm_name,
            split=args.split,
            depth=REFERENCE_SF_DEPTH,
            multipv_topk=topk,
            hash_mb=REFERENCE_SF_HASH_MB,
            uci_elo=uci_elo,
            restrict_cp_window=int(args.restrict_cp_window),
        )
        if reference_cache_path.exists():
            continue
        reference_sf_cfg = SfConfig(
            stockfish_path=args.sf_path,
            depth=REFERENCE_SF_DEPTH,
            multipv_topk=topk,
            uci_elo=uci_elo,
            restrict_cp_window=int(args.restrict_cp_window),
            temperature=1.0,
            sample=bool(args.sample),
            seed=int(args.seed),
            threads=18,
            use_gibbs=True,  # never sampled; recorded for provenance only
            hash_mb=REFERENCE_SF_HASH_MB,
        )
        print(f"Generating reference sf cache (depth={REFERENCE_SF_DEPTH}) -> {reference_cache_path}")
        generate_stockfish_cache(
            reference_sf_cfg, jsonl_path, reference_cache_path, max_rows=MAX_ROWS_SF_REF
        )

    gm_ckpt_dir = Path(args.gm_ckpt_dir_template.format(gm=args.gm_name))
    experiment2_gm_ckpt_dir = Path(args.exp2_gm_ckpt_dir_template.format(gm=args.gm_name))
    experiment3_gm_dir=Path(f"./final_experiments_for_paper/experiment3/sf_cache/{args.gm_name}")
    out_dir = Path(args.out_root.format(gm=args.gm_name, split=args.split))
    out_dir.mkdir(parents=True, exist_ok=True)

    models = build_sf_models_for_gm(
        maia_type=args.maia_type,
        device=device,
        experiment1_gm_dir=gm_ckpt_dir,
        experiment2_gm_dir=experiment2_gm_ckpt_dir,
        sf_cfgs=sf_cfgs,
    )

    results = []
    open_models = []
    try:
        for m in models:
            open_models.append(m)
            print(f"Generating data for gm {args.gm_name} and model {m.tag}...")
            # The cache holds raw MultiPV output, so it is temperature-independent;
            # Gibbs resampling is applied here at eval time using m.sf_cfg.temperature.
            cached_inference_stockfish_dpo_pairs = SFCachedPairs(str(sf_cache_path(
                args.sf_cache_template,
                gm_name=args.gm_name,
                split=args.split,
                depth=m.sf_cfg.depth,
                multipv_topk=m.sf_cfg.multipv_topk,
                hash_mb=m.sf_cfg.hash_mb,
                uci_elo=m.sf_cfg.uci_elo,
                restrict_cp_window=m.sf_cfg.restrict_cp_window,
            )))
            cached_reference_stockfish_dpo_pairs = SFCachedPairs(str(sf_cache_path(
                args.sf_cache_template,
                gm_name=args.gm_name,
                split=args.split,
                depth=REFERENCE_SF_DEPTH,
                multipv_topk=m.sf_cfg.multipv_topk,
                hash_mb=REFERENCE_SF_HASH_MB,
                uci_elo=m.sf_cfg.uci_elo,
                restrict_cp_window=m.sf_cfg.restrict_cp_window,
            )))
            base_eval_dataset = merge_inf_sf_and_reference_sf(cached_inference_stockfish_dpo_pairs, cached_reference_stockfish_dpo_pairs)

            print(f"Running eval on {len(base_eval_dataset)} dpo pairs")
            m_out = out_dir / m.tag
            m_out.mkdir(parents=True, exist_ok=True)
            res = m.run_eval(ds=base_eval_dataset, batch_size=int(args.batch_size), out_dir=m_out, gm_name=args.gm_name, n_boot=1000)
            results.append(res)
            print(f"[done w/ main eval] {m.tag} -> {m_out}")

            m.close()
            open_models.pop()
    finally:
        # build_sf_models_for_gm is a generator, so only the models actually yielded
        # so far are open. Iterating `models` again here would keep constructing new
        # ones (and new Stockfish engines) instead of cleaning up.
        for m in open_models:
            m.close()


if __name__ == "__main__":
    main()

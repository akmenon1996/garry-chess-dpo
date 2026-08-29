from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# Paper plotting defaults (IEEE CoG friendly)
# ============================================================

plt.rcParams.update(
    {
        "figure.dpi": 600,
        "savefig.dpi": 600,
        "font.size": 7,
        "axes.titlesize": 8.5,
        "axes.labelsize": 7.5,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.5,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "legend.frameon": False,
    }
)

GM_ORDER = [
    "carlsen",
    "caruana",
    "wei",
    "vincent",
    "nakamura",
    "gukesh",
    "giri",
    "firouzja",
    "praggnanandhaa",
]

DEPTHS = [0, 2, 4, 6, 8, 10, 12]
TEMPS = [0.25, 0.50, 0.75, 1.00, 1.50]
REFERENCE_RANK_BUCKETS = [1, 3, 5, 10]
REFERENCE_CP_GAP_BUCKETS = [10, 20, 40, 80, 160, 320, 640]

# Edit these after you inspect the first few plots.
BEST_TEMPS: Dict[str, float] = {
    "dpo": 0.25,
    "sft_and_dpo": 0.25,
    "sft_and_dpo_w_style_v3": 0.25,
    "sft": 0.25,
    "sft_pairwise": 0.25,
}

FIXED_DEPTH_FOR_TEMP_SWEEP = 10
OPENING_TOP_K = 6

PRIMARY_SWEEP_METRICS = [
    "p_chosen_cond_inference",
    "mrr_cond_inference",
    "entropy_cond_inference",
    "mean_logp_gap_policy",
    "mean_kl_to_maia2",
    "p_chosen_ratio_vs_maia2",
]

# Maps a depth-study family onto the experiment1 (no-Stockfish) eval it is compared
# against at depth 0. Only used when --depth0-eval-root is passed.
#
# CAVEAT: there is no depth-0 style-v3 eval under experiment1/eval_results_twic -- the
# per-GM v3 evals live in experiment2_style_model/eval_results_single_gm_twic under a
# different naming scheme. The v3 entry below therefore points at the style-v2 depth-0
# result as a stand-in, so any depth-0 point plotted for "NLL + DPO + Style-v3" is
# actually Style-v2. Do not use depth-0 v3 numbers in the paper without fixing this.
DEPTH0_METHOD_KEYS: Dict[str, str] = {
    "sft": "sft",
    "sft_pairwise": "sft_pairwise",
    "dpo": "dpo_beta=0.60",
    "sft_and_dpo": "sft_and_dpo_beta=0.60_dpo_loss_weight=0.20",
    "sft_and_dpo_w_style_v3": "sft_and_dpo_w_style_v2_beta=0.60_dpo_loss_weight=0.20_style_cp_scale=40.00_style_piece_bonus=1.00_style_positional_bonus=2.00_style_tau=0.25",
}

SELECTED_FAMILY_CONFIGS: Dict[str, Dict[str, Any]] = {
    "sft": {"depth": 12, "gibbs": True, "temperature": 0.25},
    "sft_pairwise": {"depth": 12, "gibbs": True, "temperature": 0.25},
    "dpo": {"depth": 12, "gibbs": True, "temperature": 0.25},
    "sft_and_dpo": {"depth": 12, "gibbs": True, "temperature": 0.25},
    "sft_and_dpo_w_style_v3": {"depth": 12, "gibbs": True, "temperature": 0.25},
}

FAMILY_ORDER = [
    "sft",
    "sft_pairwise",
    "dpo",
    "sft_and_dpo",
    "sft_and_dpo_w_style_v3",
]

FAMILY_LABELS = {
    "sft": "NLL",
    "sft_pairwise": "Pairwise",
    "dpo": "DPO",
    "sft_and_dpo": "NLL + DPO",
    "sft_and_dpo_w_style_v3": "NLL + DPO + Style-v3",
}

FAMILY_COLORS = {
    "sft": "#00A6A6",
    "sft_pairwise": "#7E57C2",
    "dpo": "#C0392B",
    "sft_and_dpo": "#F39C12",
    "sft_and_dpo_w_style_v3": "#6E2C00",
}

DEPTH_LINESTYLES = {
    0: (0, (1, 0)),
    2: "-",
    4: (0, (5, 1)),
    6: (0, (3, 1, 1, 1)),
    8: (0, (2, 1)),
    10: (0, (5, 2, 1, 2)),
    12: (0, (1, 1)),
}

DEPTH_COLORS = {
    0: "#111111",
    2: "#1f77b4",
    4: "#ff7f0e",
    6: "#2ca02c",
    8: "#d62728",
    10: "#9467bd",
    12: "#8c564b",
}

DEPTH_MARKERS = {
    0: "*",
    2: "o",
    4: "s",
    6: "^",
    8: "D",
    10: "P",
    12: "X",
}

T_CRIT_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}

OPENING_MOVE_LABELS = {
    "e2e4": "1.e4",
    "d2d4": "1.d4",
    "g1f3": "1.Nf3",
    "c2c4": "1.c4",
    "g2g3": "1.g3",
    "b1c3": "1.Nc3",
    "e2e3": "1.e3",
    "d2d3": "1.d3",
    "c2c3": "1.c3",
    "b2b3": "1.b3",
    "a2a3": "1.a3",
    "h2h3": "1.h3",
    "e7e5": "...e5",
    "d7d5": "...d5",
    "g8f6": "...Nf6",
    "c7c5": "...c5",
    "e7e6": "...e6",
    "c7c6": "...c6",
    "g7g6": "...g6",
    "f7f5": "...f5",
    "b8c6": "...Nc6",
    "d7d6": "...d6",
    "a7a5": "...a5",
    "h7h6": "...h6",
    "b7b6": "...b6",
    "a7a6": "...a6",
}


# ============================================================
# Parsing / discovery
# ============================================================

TAG_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "dpo",
        re.compile(
            r"^dpo_w_sf_depth_(?P<depth>\d+)_pv_(?P<pv>\d+)_cp_w_(?P<cpw>\d+)(?:_(?P<gibbs>True|False))?(?:_t(?P<temp>[0-9.]+))?$"
        ),
    ),
    (
        "sft_and_dpo",
        re.compile(
            r"^sft_and_dpo_beta=(?P<beta>[0-9.]+)_d_(?P<depth>\d+)_pv_(?P<pv>\d+)_cp_w_(?P<cpw>\d+)(?:_(?P<gibbs>True|False))?(?:_t(?P<temp>[0-9.]+))?$"
        ),
    ),
    (
        "sft_and_dpo_w_style_v3",
        re.compile(
            r"^sft_and_dpo_w_style_v3_d_(?P<depth>\d+)_pv_(?P<pv>\d+)_cp_w_(?P<cpw>\d+)(?:_(?P<gibbs>True|False))?(?:_t(?P<temp>[0-9.]+))?(?:_.*)?$"
        ),
    ),
    (
        "sft_pairwise",
        re.compile(
            r"^sft_pairwise_d_(?P<depth>\d+)_pv_(?P<pv>\d+)_cp_w_(?P<cpw>\d+)(?:_(?P<gibbs>True|False))?(?:_t(?P<temp>[0-9.]+))?$"
        ),
    ),
    (
        "sft",
        re.compile(
            r"^sft_d_(?P<depth>\d+)_pv_(?P<pv>\d+)_cp_w_(?P<cpw>\d+)(?:_(?P<gibbs>True|False))?(?:_t(?P<temp>[0-9.]+))?$"
        ),
    ),
]


@dataclass(frozen=True)
class RunKey:
    gm: str
    family: str
    depth: int
    gibbs: bool
    temperature: float
    tag: str


@dataclass
class RunRecord:
    key: RunKey
    run_dir: Path
    summary_path: Path
    summary: Dict[str, Any]
    per_row_path: Optional[Path] = None
    opening_probe_path: Optional[Path] = None
    source: str = "experiment3"


def parse_tag(tag: str) -> Optional[RunKey]:
    for family, pattern in TAG_PATTERNS:
        m = pattern.match(tag)
        if not m:
            continue
        gd = m.groupdict()
        depth = int(gd["depth"])
        gibbs = gd.get("gibbs") != "False"
        temp = float(gd["temp"]) if gd.get("temp") else 1.00
        return RunKey(
            gm="",
            family=family,
            depth=depth,
            gibbs=gibbs,
            temperature=temp,
            tag=tag,
        )
    return None


def _find_summary_json(run_dir: Path) -> Optional[Path]:
    candidates = sorted(run_dir.glob("eval_results__*.json"))
    if candidates:
        return candidates[0]
    return None


def _find_per_row_json(run_dir: Path) -> Optional[Path]:
    candidates = sorted(run_dir.glob("eval_per_row__*.jsonl"))
    if candidates:
        return candidates[0]
    return None


def discover_runs(eval_root: Path, gm_order: Sequence[str]) -> List[RunRecord]:
    records: List[RunRecord] = []
    for gm in gm_order:
        gm_root = eval_root / gm / "family_eval_val"
        if not gm_root.exists():
            print(f"[WARN] Missing GM folder: {gm_root}")
            continue
        for run_dir in sorted(gm_root.iterdir()):
            if not run_dir.is_dir():
                continue
            parsed = parse_tag(run_dir.name)
            if parsed is None:
                continue
            summary_path = _find_summary_json(run_dir)
            if summary_path is None:
                print(f"[WARN] Missing summary JSON inside {run_dir}")
                continue
            with summary_path.open("r", encoding="utf-8") as f:
                summary = json.load(f)
            key = RunKey(
                gm=gm,
                family=parsed.family,
                depth=parsed.depth,
                gibbs=parsed.gibbs,
                temperature=parsed.temperature,
                tag=parsed.tag,
            )
            records.append(
                RunRecord(
                    key=key,
                    run_dir=run_dir,
                    summary_path=summary_path,
                    summary=summary,
                    per_row_path=_find_per_row_json(run_dir),
                    source="experiment3",
                )
            )
    return records


def discover_depth0_runs(eval_root: Path, gm_order: Sequence[str]) -> List[RunRecord]:
    records: List[RunRecord] = []
    for gm in gm_order:
        gm_root = eval_root / gm
        if not gm_root.exists():
            print(f"[WARN] Missing depth-0 GM folder: {gm_root}")
            continue
        for family, method_key in DEPTH0_METHOD_KEYS.items():
            summary_path = gm_root / f"eval_results_extended_{method_key}_val.json"
            if not summary_path.exists():
                summary_path = gm_root / f"eval_results_{method_key}_val.json"
            if not summary_path.exists():
                print(f"[WARN] Missing depth-0 summary JSON for {gm}/{family}: {method_key}")
                continue
            with summary_path.open("r", encoding="utf-8") as f:
                summary = json.load(f)
            per_row_path = gm_root / f"eval_per_row_metrics_{method_key}_val.jsonl"
            if not per_row_path.exists():
                per_row_path = None
            opening_probe_path = gm_root / f"opening_probe_policy_{method_key}.json"
            if not opening_probe_path.exists():
                opening_probe_path = None

            base_tag = f"depth0::{method_key}"
            base_run_dir = gm_root
            records.append(
                RunRecord(
                    key=RunKey(
                        gm=gm,
                        family=family,
                        depth=0,
                        gibbs=False,
                        temperature=1.00,
                        tag=base_tag,
                    ),
                    run_dir=base_run_dir,
                    summary_path=summary_path,
                    summary=summary,
                    per_row_path=per_row_path,
                    opening_probe_path=opening_probe_path,
                    source="experiment1_depth0",
                )
            )
            for temp in TEMPS:
                records.append(
                    RunRecord(
                        key=RunKey(
                            gm=gm,
                            family=family,
                            depth=0,
                            gibbs=True,
                            temperature=float(temp),
                            tag=f"{base_tag}::gibbs_t{temp:.2f}",
                        ),
                        run_dir=base_run_dir,
                        summary_path=summary_path,
                        summary=summary,
                        per_row_path=per_row_path,
                        opening_probe_path=opening_probe_path,
                        source="experiment1_depth0",
                    )
                )
    return records


# ============================================================
# Metric extraction
# ============================================================


def _safe_get(d: Dict[str, Any], path: Sequence[str], default: float = float("nan")) -> float:
    cur: Any = d
    for part in path:
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return default


def get_main_metric(summary: Dict[str, Any], metric_name: str) -> float:
    # Use inference-conditioned Stockfish summary when available.
    if metric_name == "p_chosen_cond_inference":
        return _safe_get(summary, ["stockfish", "metrics", "p_chosen_cond_inference", "mean"])
    if metric_name == "mrr_cond_inference":
        value = _safe_get(summary, ["stockfish", "metrics", "chosen_mrr_inference", "mean"])
        if np.isfinite(value):
            return value
        return _safe_get(summary, ["bootstrap_ci_row", "mrr", "mean"])
    if metric_name == "top1_cond_inference":
        return _safe_get(summary, ["stockfish", "metrics", "cand_hit1", "mean"])
    if metric_name == "top3_cond_inference":
        return _safe_get(summary, ["stockfish", "metrics", "cand_hit3", "mean"])
    if metric_name == "top5_cond_inference":
        return _safe_get(summary, ["stockfish", "metrics", "cand_hit5", "mean"])
    if metric_name == "top10_cond_inference":
        return _safe_get(summary, ["stockfish", "metrics", "cand_hit10", "mean"])
    if metric_name == "entropy_cond_inference":
        return _safe_get(summary, ["stockfish", "metrics", "entropy_cond_inference", "mean"])
    if metric_name == "mean_logp_gap_policy":
        value = _safe_get(summary, ["mean_logp_gap_policy_chosen_rejected"])
        if np.isfinite(value):
            return value
        return _safe_get(summary, ["bootstrap_ci_row", "mean_logp_gap_pi", "mean"])
    if metric_name == "mean_kl_to_maia2":
        value = _safe_get(summary, ["mean_kl"])
        if np.isfinite(value):
            return value
        return _safe_get(summary, ["stockfish", "metrics", "kl_q_vs_base", "mean"])
    if metric_name == "mean_p_chosen_base_maia2":
        value = _safe_get(summary, ["mean_p_chosen_base"])
        if np.isfinite(value):
            return value
        return _safe_get(summary, ["bootstrap_ci_row", "mean_p_chosen_pi", "mean"])
    raise KeyError(f"Unsupported metric_name: {metric_name}")


def get_rank_bucket_metric(
    summary: Dict[str, Any],
    rank_bucket: int,
    metric_name: str = "p_chosen_cond_inference",
    bucket_kind: str = "exact",
    engine_source: str = "reference",
) -> float:
    if bucket_kind == "exact":
        path = [
            "stockfish",
            "chosen_quality_by_rank_exact",
            engine_source,
            str(rank_bucket),
            metric_name,
            "mean",
        ]
    elif bucket_kind == "leq":
        path = [
            "stockfish",
            "chosen_quality_by_rank_leq",
            engine_source,
            str(rank_bucket),
            metric_name,
            "mean",
        ]
    else:
        raise ValueError(f"Unsupported bucket_kind: {bucket_kind}")
    return _safe_get(summary, path)


def get_cp_gap_bucket_metric(
    summary: Dict[str, Any],
    cp_gap_bucket: int,
    metric_name: str = "p_chosen_cond_inference",
    engine_source: str = "reference",
) -> float:
    return _safe_get(
        summary,
        [
            "stockfish",
            "chosen_quality_by_cp_gap_to_best",
            engine_source,
            str(cp_gap_bucket),
            metric_name,
            "mean",
        ],
    )


# ============================================================
# Aggregation
# ============================================================


def t_critical_95(n: int) -> float:
    if n <= 1:
        return float("nan")
    df = n - 1
    if df in T_CRIT_95:
        return T_CRIT_95[df]
    return 1.96


def mean_ci(values: Sequence[float]) -> Tuple[float, float, float, int]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    n = int(arr.size)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    mean = float(arr.mean())
    if n == 1:
        return mean, mean, mean, 1
    sem = float(arr.std(ddof=1) / math.sqrt(n))
    half = t_critical_95(n) * sem
    return mean, mean - half, mean + half, n


def build_records_table(records: Sequence[RunRecord]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for rec in records:
        p_chosen_cond_inference = get_main_metric(rec.summary, "p_chosen_cond_inference")
        mrr_cond_inference = get_main_metric(rec.summary, "mrr_cond_inference")
        entropy_cond_inference = get_main_metric(rec.summary, "entropy_cond_inference")
        mean_logp_gap_policy = get_main_metric(rec.summary, "mean_logp_gap_policy")
        mean_kl_to_maia2 = get_main_metric(rec.summary, "mean_kl_to_maia2")
        mean_p_chosen_base_maia2 = get_main_metric(rec.summary, "mean_p_chosen_base_maia2")
        if np.isfinite(p_chosen_cond_inference) and np.isfinite(mean_p_chosen_base_maia2) and mean_p_chosen_base_maia2 > 0.0:
            p_chosen_ratio_vs_maia2 = p_chosen_cond_inference / mean_p_chosen_base_maia2
        else:
            p_chosen_ratio_vs_maia2 = float("nan")
        rows.append(
            {
                "gm": rec.key.gm,
                "family": rec.key.family,
                "depth": rec.key.depth,
                "gibbs": rec.key.gibbs,
                "temperature": rec.key.temperature,
                "tag": rec.key.tag,
                "source": rec.source,
                "summary_path": str(rec.summary_path),
                "per_row_path": str(rec.per_row_path) if rec.per_row_path else None,
                "opening_probe_path": str(rec.opening_probe_path) if rec.opening_probe_path else None,
                "p_chosen_cond_inference": p_chosen_cond_inference,
                "mrr_cond_inference": mrr_cond_inference,
                "entropy_cond_inference": entropy_cond_inference,
                "mean_logp_gap_policy": mean_logp_gap_policy,
                "mean_kl_to_maia2": mean_kl_to_maia2,
                "mean_p_chosen_base_maia2": mean_p_chosen_base_maia2,
                "p_chosen_ratio_vs_maia2": p_chosen_ratio_vs_maia2,
                "top1_cond_inference": get_main_metric(rec.summary, "top1_cond_inference"),
                "top3_cond_inference": get_main_metric(rec.summary, "top3_cond_inference"),
                "top5_cond_inference": get_main_metric(rec.summary, "top5_cond_inference"),
                "top10_cond_inference": get_main_metric(rec.summary, "top10_cond_inference"),
                **{
                    f"rank_exact_ref_{r}_pchosen": get_rank_bucket_metric(
                        rec.summary,
                        rank_bucket=r,
                        metric_name="p_chosen_cond_inference",
                        bucket_kind="exact",
                        engine_source="reference",
                    )
                    for r in REFERENCE_RANK_BUCKETS
                },
                **{
                    f"rank_leq_ref_{r}_pchosen": get_rank_bucket_metric(
                        rec.summary,
                        rank_bucket=r,
                        metric_name="p_chosen_cond_inference",
                        bucket_kind="leq",
                        engine_source="reference",
                    )
                    for r in REFERENCE_RANK_BUCKETS
                },
                **{
                    f"cp_gap_ref_{gap}_pchosen": get_cp_gap_bucket_metric(
                        rec.summary,
                        cp_gap_bucket=gap,
                        metric_name="p_chosen_cond_inference",
                        engine_source="reference",
                    )
                    for gap in REFERENCE_CP_GAP_BUCKETS
                },
            }
        )
    return pd.DataFrame(rows)


# ============================================================
# Plot helpers
# ============================================================


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    ensure_dir(out_dir)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


def nice_metric_label(metric: str) -> str:
    mapping = {
        "p_chosen_cond_inference": "P(chosen | inference candidates)",
        "mrr_cond_inference": "MRR (inference candidates)",
        "entropy_cond_inference": "Entropy (inference candidates)",
        "mean_logp_gap_policy": "Mean logp gap (chosen - rejected)",
        "mean_kl_to_maia2": "KL(policy || Maia2)",
        "mean_p_chosen_base_maia2": "P(chosen | Maia2 base)",
        "p_chosen_ratio_vs_maia2": "P(chosen | policy) / P(chosen | Maia2)",
        "top1_cond_inference": "Recall@1 (inference candidates)",
        "top3_cond_inference": "Recall@3 (inference candidates)",
        "top5_cond_inference": "Recall@5 (inference candidates)",
        "top10_cond_inference": "Recall@10 (inference candidates)",
    }
    return mapping.get(metric, metric)


def plot_line_with_ci(
    ax: plt.Axes,
    x: Sequence[float],
    means: Sequence[float],
    lows: Sequence[float],
    highs: Sequence[float],
    *,
    color: str,
    label: str,
    linestyle: Any = "-",
    marker: str = "o",
    alpha_fill: float = 0.14,
) -> None:
    x_arr = np.asarray(x, dtype=float)
    m_arr = np.asarray(means, dtype=float)
    lo_arr = np.asarray(lows, dtype=float)
    hi_arr = np.asarray(highs, dtype=float)
    mask = np.isfinite(m_arr)
    if not mask.any():
        return
    ax.plot(x_arr[mask], m_arr[mask], color=color, label=label, linestyle=linestyle, marker=marker)
    if np.isfinite(lo_arr[mask]).any() and np.isfinite(hi_arr[mask]).any():
        ax.fill_between(x_arr[mask], lo_arr[mask], hi_arr[mask], color=color, alpha=alpha_fill)


def aggregate_over_gms(
    df: pd.DataFrame,
    *,
    group_cols: Sequence[str],
    value_col: str,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if df.empty:
        return pd.DataFrame()
    grouped = df.groupby(list(group_cols), dropna=False)
    for group_key, subdf in grouped:
        values = [float(v) for v in subdf[value_col].tolist() if pd.notna(v)]
        mean, lo, hi, n = mean_ci(values)
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        row = {col: val for col, val in zip(group_cols, group_key)}
        row.update({"mean": mean, "ci_lo": lo, "ci_hi": hi, "n_gms": n})
        rows.append(row)
    return pd.DataFrame(rows)


def family_label(family: str) -> str:
    return FAMILY_LABELS.get(family, family)


def add_legend_if_handles(ax: plt.Axes, **kwargs: Any) -> None:
    handles, labels = ax.get_legend_handles_labels()
    filtered = [(h, l) for h, l in zip(handles, labels) if l and not str(l).startswith("_")]
    if filtered:
        h2, l2 = zip(*filtered)
        ax.legend(h2, l2, **kwargs)


# ============================================================
# Main figures
# ============================================================


def plot_family_depth_sweep(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    metric_col: str = "p_chosen_cond_inference",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.2), sharey=True, constrained_layout=True)
    for ax, gibbs in zip(axes, [False, True]):
        for family in FAMILY_ORDER:
            temp = BEST_TEMPS[family] if gibbs else 1.00
            sub = df[
                (df["family"] == family)
                & (df["gibbs"] == gibbs)
                & np.isclose(df["temperature"], temp)
                & (df["depth"].isin(DEPTHS))
            ]
            agg = aggregate_over_gms(sub, group_cols=["depth"], value_col=metric_col).sort_values("depth")
            if agg.empty:
                continue
            plot_line_with_ci(
                ax,
                agg["depth"],
                agg["mean"],
                agg["ci_lo"],
                agg["ci_hi"],
                color=FAMILY_COLORS[family],
                label=family_label(family),
                linestyle="-",
                marker="o",
            )
        ax.set_title(f"{'Gibbs' if gibbs else 'No Gibbs'}")
        ax.set_xlabel("Inference Stockfish depth")
        ax.set_xticks(DEPTHS)
        ax.set_xlim(min(DEPTHS) - 0.4, max(DEPTHS) + 0.4)
    axes[0].set_ylabel(nice_metric_label(metric_col))
    add_legend_if_handles(axes[1], ncol=1, loc="best")
    fig.suptitle("Depth sweep by training family", y=1.03)
    save_figure(fig, out_dir, f"depth_sweep_by_family__{metric_col}")


def plot_temp_sweep_fixed_depth(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    fixed_depth: int,
    metric_col: str = "p_chosen_cond_inference",
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 5.8), sharey=True, constrained_layout=True)
    axes_flat = axes.flatten()

    for idx, family in enumerate(FAMILY_ORDER):
        ax = axes_flat[idx]
        gibbs_sub = df[
            (df["family"] == family)
            & (df["gibbs"] == True)
            & (df["depth"] == fixed_depth)
            & (df["temperature"].isin(TEMPS))
        ]
        gibbs_agg = aggregate_over_gms(gibbs_sub, group_cols=["temperature"], value_col=metric_col).sort_values("temperature")
        if not gibbs_agg.empty:
            plot_line_with_ci(
                ax,
                gibbs_agg["temperature"],
                gibbs_agg["mean"],
                gibbs_agg["ci_lo"],
                gibbs_agg["ci_hi"],
                color=FAMILY_COLORS[family],
                label="Gibbs sweep",
                linestyle="-",
                marker="o",
                alpha_fill=0.16,
            )
            metric_vals = pd.to_numeric(gibbs_agg["mean"], errors="coerce")
            valid_mask = metric_vals.notna()
            if valid_mask.any():
                gibbs_valid = gibbs_agg.loc[valid_mask].copy()
                best_idx = select_best_metric_idx(gibbs_valid, metric_col)
                best_temp = float(gibbs_valid.loc[best_idx, "temperature"])
                best_val = float(gibbs_valid.loc[best_idx, "mean"])
                ax.scatter([best_temp], [best_val], s=36, color="black", marker="*", zorder=5, label="Best observed")

        nogibbs_sub = df[
            (df["family"] == family)
            & (df["gibbs"] == False)
            & (df["depth"] == fixed_depth)
            & np.isclose(df["temperature"], 1.00)
        ]
        nogibbs_agg = aggregate_over_gms(nogibbs_sub, group_cols=["depth"], value_col=metric_col)
        if not nogibbs_agg.empty:
            base_mean = float(nogibbs_agg.iloc[0]["mean"])
            base_lo = float(nogibbs_agg.iloc[0]["ci_lo"])
            base_hi = float(nogibbs_agg.iloc[0]["ci_hi"])
            xs = np.asarray(TEMPS, dtype=float)
            ax.plot(xs, np.full_like(xs, base_mean), color="#444444", linestyle="--", marker="None", label="No-Gibbs baseline")
            if np.isfinite(base_lo) and np.isfinite(base_hi):
                ax.fill_between(xs, np.full_like(xs, base_lo), np.full_like(xs, base_hi), color="#777777", alpha=0.10)

        ax.set_title(family_label(family))
        ax.set_xlabel("Temperature")
        ax.set_xticks(TEMPS)
        ax.set_xlim(min(TEMPS) - 0.05, max(TEMPS) + 0.05)
        add_legend_if_handles(ax, ncol=1, loc="best")

    axes[0, 0].set_ylabel(nice_metric_label(metric_col))
    axes[1, 0].set_ylabel(nice_metric_label(metric_col))
    axes_flat[-1].axis("off")
    fig.suptitle(f"Fixed-depth temperature sweep (depth={fixed_depth})", y=1.02)
    save_figure(fig, out_dir, f"temp_sweep_depth_{fixed_depth}__{metric_col}")


def plot_cross_family_best_temp_depth_comparison(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    metric_col: str = "p_chosen_cond_inference",
) -> None:
    # This is the "big graph" requested: x=depth, y=p(chosen inference), lines=families.
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.2), sharey=True, constrained_layout=True)
    for ax, gibbs in zip(axes, [False, True]):
        for family in FAMILY_ORDER:
            chosen_temp = BEST_TEMPS[family] if gibbs else 1.00
            sub = df[
                (df["family"] == family)
                & (df["gibbs"] == gibbs)
                & np.isclose(df["temperature"], chosen_temp)
            ]
            agg = aggregate_over_gms(sub, group_cols=["depth"], value_col=metric_col).sort_values("depth")
            if agg.empty:
                continue
            plot_line_with_ci(
                ax,
                agg["depth"],
                agg["mean"],
                agg["ci_lo"],
                agg["ci_hi"],
                color=FAMILY_COLORS[family],
                label=family_label(family),
                linestyle="-",
                marker="o",
            )
        ax.set_title(f"{'Gibbs' if gibbs else 'No Gibbs'}")
        ax.set_xlabel("Inference Stockfish depth")
        ax.set_xticks(DEPTHS)
    axes[0].set_ylabel(nice_metric_label(metric_col))
    add_legend_if_handles(axes[1], ncol=1, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    fig.suptitle("Cross-family depth comparison using chosen best temperatures", y=1.03)
    save_figure(fig, out_dir, f"cross_family_best_temp_depth__{metric_col}")


def plot_reference_rank_conditioning(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    family: str,
    bucket_kind: str = "exact",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.2), sharey=True, constrained_layout=True)
    ranks = REFERENCE_RANK_BUCKETS
    col_prefix = "rank_exact_ref" if bucket_kind == "exact" else "rank_leq_ref"

    for ax, gibbs in zip(axes, [False, True]):
        chosen_temp = BEST_TEMPS[family] if gibbs else 1.00
        fam = df[
            (df["family"] == family)
            & (df["gibbs"] == gibbs)
            & np.isclose(df["temperature"], chosen_temp)
            & (df["depth"].isin(DEPTHS))
        ]
        for depth in DEPTHS:
            sub = fam[fam["depth"] == depth]
            means, los, his, xs = [], [], [], []
            for rank in ranks:
                col = f"{col_prefix}_{rank}_pchosen"
                agg = aggregate_over_gms(sub, group_cols=["depth"], value_col=col)
                if agg.empty:
                    means.append(float("nan"))
                    los.append(float("nan"))
                    his.append(float("nan"))
                else:
                    means.append(float(agg.iloc[0]["mean"]))
                    los.append(float(agg.iloc[0]["ci_lo"]))
                    his.append(float(agg.iloc[0]["ci_hi"]))
                xs.append(rank)
            plot_line_with_ci(
                ax,
                xs,
                means,
                los,
                his,
                color=DEPTH_COLORS.get(depth, FAMILY_COLORS[family]),
                label=f"d={depth}",
                linestyle=DEPTH_LINESTYLES.get(depth, "-"),
                marker=DEPTH_MARKERS.get(depth, "o"),
            )
        title_bucket = "exact rank" if bucket_kind == "exact" else "rank ≤ k"
        ax.set_title(f"{family_label(family)} — {'Gibbs' if gibbs else 'No Gibbs'}")
        ax.set_xlabel(f"Reference-engine {title_bucket}")
        ax.set_xticks(ranks)
    axes[0].set_ylabel("P(chosen | inference candidates)")
    add_legend_if_handles(axes[1], ncol=2, loc="best")
    fig.suptitle(f"Reference-engine rank conditioning ({family_label(family)})", y=1.03)
    save_figure(fig, out_dir, f"rank_{bucket_kind}_conditioning__{family}")


def plot_reference_cp_gap_conditioning(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    family: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.2), sharey=True, constrained_layout=True)
    gaps = REFERENCE_CP_GAP_BUCKETS
    for ax, gibbs in zip(axes, [False, True]):
        chosen_temp = BEST_TEMPS[family] if gibbs else 1.00
        fam = df[
            (df["family"] == family)
            & (df["gibbs"] == gibbs)
            & np.isclose(df["temperature"], chosen_temp)
            & (df["depth"].isin(DEPTHS))
        ]
        for depth in DEPTHS:
            sub = fam[fam["depth"] == depth]
            means, los, his, xs = [], [], [], []
            for gap in gaps:
                col = f"cp_gap_ref_{gap}_pchosen"
                agg = aggregate_over_gms(sub, group_cols=["depth"], value_col=col)
                if agg.empty:
                    means.append(float("nan"))
                    los.append(float("nan"))
                    his.append(float("nan"))
                else:
                    means.append(float(agg.iloc[0]["mean"]))
                    los.append(float(agg.iloc[0]["ci_lo"]))
                    his.append(float(agg.iloc[0]["ci_hi"]))
                xs.append(gap)
            plot_line_with_ci(
                ax,
                xs,
                means,
                los,
                his,
                color=DEPTH_COLORS.get(depth, FAMILY_COLORS[family]),
                label=f"d={depth}",
                linestyle=DEPTH_LINESTYLES.get(depth, "-"),
                marker=DEPTH_MARKERS.get(depth, "o"),
            )
        ax.set_title(f"{family_label(family)} — {'Gibbs' if gibbs else 'No Gibbs'}")
        ax.set_xlabel("Reference-engine CP gap bucket")
        ax.set_xticks(gaps)
        ax.set_xscale("log", base=2)
    axes[0].set_ylabel("P(chosen | inference candidates)")
    add_legend_if_handles(axes[1], ncol=2, loc="best")
    fig.suptitle(f"Reference-engine CP-gap conditioning ({family_label(family)})", y=1.03)
    save_figure(fig, out_dir, f"cp_gap_conditioning__{family}")


def plot_family_temperature_detail(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    family: str,
    fixed_depth: int,
    metric_col: str = "p_chosen_cond_inference",
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(4.8, 3.2), constrained_layout=True)

    gibbs_sub = df[
        (df["family"] == family)
        & (df["gibbs"] == True)
        & (df["depth"] == fixed_depth)
        & (df["temperature"].isin(TEMPS))
    ]
    gibbs_agg = aggregate_over_gms(gibbs_sub, group_cols=["temperature"], value_col=metric_col).sort_values("temperature")
    if not gibbs_agg.empty:
        plot_line_with_ci(
            ax,
            gibbs_agg["temperature"],
            gibbs_agg["mean"],
            gibbs_agg["ci_lo"],
            gibbs_agg["ci_hi"],
            color=FAMILY_COLORS[family],
            label="Gibbs sweep",
            linestyle="-",
            marker="o",
            alpha_fill=0.18,
        )
        metric_vals = pd.to_numeric(gibbs_agg["mean"], errors="coerce")
        valid_mask = metric_vals.notna()
        if valid_mask.any():
            gibbs_valid = gibbs_agg.loc[valid_mask].copy()
            best_idx = select_best_metric_idx(gibbs_valid, metric_col)
            best_temp = float(gibbs_valid.loc[best_idx, "temperature"])
            best_val = float(gibbs_valid.loc[best_idx, "mean"])
            ax.scatter([best_temp], [best_val], s=42, color="black", marker="*", zorder=5, label=f"Best={best_temp:.2f}")

    nogibbs_sub = df[
        (df["family"] == family)
        & (df["gibbs"] == False)
        & (df["depth"] == fixed_depth)
        & np.isclose(df["temperature"], 1.00)
    ]
    nogibbs_agg = aggregate_over_gms(nogibbs_sub, group_cols=["depth"], value_col=metric_col)
    if not nogibbs_agg.empty:
        base_mean = float(nogibbs_agg.iloc[0]["mean"])
        base_lo = float(nogibbs_agg.iloc[0]["ci_lo"])
        base_hi = float(nogibbs_agg.iloc[0]["ci_hi"])
        xs = np.asarray(TEMPS, dtype=float)
        ax.plot(xs, np.full_like(xs, base_mean), color="#444444", linestyle="--", label="No-Gibbs baseline")
        if np.isfinite(base_lo) and np.isfinite(base_hi):
            ax.fill_between(xs, np.full_like(xs, base_lo), np.full_like(xs, base_hi), color="#777777", alpha=0.10)

    ax.set_title(f"{family_label(family)} temperature sweep")
    ax.set_xlabel("Gibbs temperature")
    ax.set_ylabel(nice_metric_label(metric_col))
    ax.set_xticks(TEMPS)
    ax.set_xlim(min(TEMPS) - 0.05, max(TEMPS) + 0.05)
    add_legend_if_handles(ax, ncol=1, loc="best")
    save_figure(fig, out_dir, f"temp_sweep_detail__{family}__depth_{fixed_depth}__{metric_col}")


def export_observed_best_temps(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    fixed_depth: int,
    metric_col: str = "p_chosen_cond_inference",
) -> None:
    rows = []
    for family in FAMILY_ORDER:
        gibbs_sub = df[
            (df["family"] == family)
            & (df["gibbs"] == True)
            & (df["depth"] == fixed_depth)
            & (df["temperature"].isin(TEMPS))
        ]
        gibbs_agg = aggregate_over_gms(gibbs_sub, group_cols=["temperature"], value_col=metric_col).sort_values("temperature")
        if gibbs_agg.empty:
            rows.append({"family": family, "label": family_label(family), "fixed_depth": fixed_depth, "metric": metric_col, "best_observed_temp": np.nan, "best_observed_mean": np.nan})
            continue
        metric_vals = pd.to_numeric(gibbs_agg["mean"], errors="coerce")
        valid_mask = metric_vals.notna()

        if valid_mask.any():
            gibbs_valid = gibbs_agg.loc[valid_mask].copy()
            best_idx = select_best_metric_idx(gibbs_valid, metric_col)
            best_temp = float(gibbs_valid.loc[best_idx, "temperature"])
            best_mean = float(gibbs_valid.loc[best_idx, "mean"])
        else:
            best_temp = 1.00
            best_mean = float("nan")

        rows.append({
            "family": family,
            "label": family_label(family),
            "fixed_depth": fixed_depth,
            "metric": metric_col,
            "best_observed_temp": best_temp,
            "best_observed_mean": best_mean,
        })
    pd.DataFrame(rows).to_csv(out_dir / f"best_observed_temps__depth_{fixed_depth}__{metric_col}.csv", index=False)


def summarize_best_family_configs(
    df: pd.DataFrame,
    *,
    metric_col: str = "p_chosen_cond_inference",
) -> pd.DataFrame:
    grouped = aggregate_over_gms(
        df,
        group_cols=["family", "depth", "gibbs", "temperature"],
        value_col=metric_col,
    )
    if grouped.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for family in FAMILY_ORDER:
        fam = grouped[grouped["family"] == family].copy()
        if fam.empty:
            continue
        metric_vals = pd.to_numeric(fam["mean"], errors="coerce")
        valid_mask = metric_vals.notna()
        if not valid_mask.any():
            continue
        fam_valid = fam.loc[valid_mask].copy()
        best_idx = select_best_metric_idx(fam_valid, metric_col)
        best_row = fam_valid.loc[best_idx]
        rows.append(
            {
                "family": family,
                "label": family_label(family),
                "metric": metric_col,
                "depth": int(best_row["depth"]),
                "gibbs": bool(best_row["gibbs"]),
                "temperature": float(best_row["temperature"]),
                "mean": float(best_row["mean"]),
                "ci_lo": float(best_row["ci_lo"]),
                "ci_hi": float(best_row["ci_hi"]),
                "n_gms": int(best_row["n_gms"]),
            }
        )
    return pd.DataFrame(rows)


def export_best_family_configs(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    metric_col: str = "p_chosen_cond_inference",
) -> pd.DataFrame:
    best_df = summarize_best_family_configs(df, metric_col=metric_col)
    if not best_df.empty:
        best_df.to_csv(out_dir / f"best_family_configs__{metric_col}.csv", index=False)
    return best_df


# ============================================================
# Reporting / exports
# ============================================================


def export_run_table(df: pd.DataFrame, out_dir: Path) -> None:
    ensure_dir(out_dir)
    df.sort_values(["family", "gibbs", "temperature", "depth", "gm"]).to_csv(
        out_dir / "depth_study_run_table.csv", index=False
    )


def export_best_temp_stub(out_dir: Path) -> None:
    rows = []
    for family in FAMILY_ORDER:
        rows.append({"family": family, "label": family_label(family), "best_temp": BEST_TEMPS[family]})
    pd.DataFrame(rows).to_csv(out_dir / "best_temps_used.csv", index=False)


def export_selected_family_configs(out_dir: Path) -> pd.DataFrame:
    rows = []
    for family in FAMILY_ORDER:
        cfg = SELECTED_FAMILY_CONFIGS[family]
        rows.append(
            {
                "family": family,
                "label": family_label(family),
                "depth": int(cfg["depth"]),
                "gibbs": bool(cfg["gibbs"]),
                "temperature": float(cfg["temperature"]),
                "depth0_method_key": DEPTH0_METHOD_KEYS.get(family),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "selected_family_configs.csv", index=False)
    return df


def opening_move_label(uci: str) -> str:
    return OPENING_MOVE_LABELS.get(uci, uci)


def metric_prefers_lower(metric_col: str) -> bool:
    return metric_col in {"mean_kl_to_maia2"}


def select_best_metric_idx(df: pd.DataFrame, metric_col: str) -> Any:
    metric_vals = pd.to_numeric(df["mean"], errors="coerce")
    return metric_vals.idxmin() if metric_prefers_lower(metric_col) else metric_vals.idxmax()


def extract_opening_distribution(summary: Dict[str, Any], key: str) -> Dict[str, float]:
    raw = _safe_get_nested(summary, ["stockfish", "sf_opening_summary", key], default=[])
    dist: Dict[str, float] = {}
    if not isinstance(raw, list):
        return dist
    for item in raw:
        if not isinstance(item, dict):
            continue
        uci = item.get("uci")
        prob = item.get("p")
        if not isinstance(uci, str):
            continue
        try:
            dist[uci] = float(prob)
        except (TypeError, ValueError):
            continue
    return dist


def _safe_get_nested(d: Dict[str, Any], path: Sequence[str], default: Any = None) -> Any:
    cur: Any = d
    for part in path:
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def load_per_row_df(path: Optional[Path]) -> Optional[pd.DataFrame]:
    if path is None or not path.exists():
        return None
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".jsonl", ".json"}:
        return pd.read_json(path, lines=True)
    return None


def load_opening_probe(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_opening_distribution_from_record(rec: RunRecord, key: str) -> Dict[str, float]:
    probe = load_opening_probe(rec.opening_probe_path)
    if probe:
        probe_key = "white_first_move_probs" if key == "ply0_white" else "black_first_move_probs"
        raw = probe.get(probe_key, {}) or {}
        if isinstance(raw, dict):
            return {str(k): float(v) for k, v in raw.items() if v is not None}
    return extract_opening_distribution(rec.summary, key)


def _compute_engine_likeness_from_df(df: pd.DataFrame) -> pd.Series:
    pred_gap = pd.to_numeric(df.get("pred_cp_gap_to_engine_best"), errors="coerce")

    def fallback_pred_gap_from_stockfish(stockfish_obj: Any) -> float:
        if not isinstance(stockfish_obj, dict):
            return float("nan")
        best_cp = stockfish_obj.get("best_cp_all")
        moves = stockfish_obj.get("sf_moves_returned")
        try:
            best_cp = float(best_cp)
        except Exception:
            return float("nan")
        if not isinstance(moves, list) or len(moves) == 0:
            return float("nan")
        cps: List[float] = []
        for item in moves:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            try:
                cps.append(float(item[1]))
            except Exception:
                continue
        if not cps:
            return float("nan")
        return best_cp - min(cps)

    if "stockfish" in df.columns:
        pred_gap = pred_gap.fillna(df["stockfish"].apply(fallback_pred_gap_from_stockfish))
    return pred_gap


def compute_record_engine_diagnostics(rec: RunRecord) -> Optional[Dict[str, Any]]:
    df = load_per_row_df(rec.per_row_path)
    if df is None or df.empty:
        return None

    work = df.copy()
    p_ref_col = "p_chosen_ref" if "p_chosen_ref" in work.columns else ("p_chosen_base" if "p_chosen_base" in work.columns else None)
    rank_ref_col = "rank_chosen_base" if "rank_chosen_base" in work.columns else ("chosen_rank_reference" if "chosen_rank_reference" in work.columns else None)
    if p_ref_col is None or rank_ref_col is None or "p_chosen_pi" not in work.columns:
        return None

    work["p_chosen_pi_num"] = pd.to_numeric(work["p_chosen_pi"], errors="coerce")
    work["p_chosen_ref_num"] = pd.to_numeric(work[p_ref_col], errors="coerce")
    work["entropy_pi_num"] = pd.to_numeric(work.get("entropy_pi"), errors="coerce")
    work["entropy_ref_num"] = pd.to_numeric(work.get("entropy_ref"), errors="coerce")
    work["rank_ref_num"] = pd.to_numeric(work[rank_ref_col], errors="coerce")
    work["pred_cp_gap_num"] = _compute_engine_likeness_from_df(work)

    valid_prob = ~(work["p_chosen_pi_num"].isna() | work["p_chosen_ref_num"].isna() | work["pred_cp_gap_num"].isna())
    valid_prob &= work["p_chosen_ref_num"] > 0.0
    valid_ent = ~(work["entropy_pi_num"].isna() | work["entropy_ref_num"].isna() | work["pred_cp_gap_num"].isna())
    valid_ent &= work["entropy_ref_num"] > 0.0
    valid_rank = ~(work["rank_ref_num"].isna())

    if valid_prob.sum() == 0 and valid_ent.sum() == 0 and valid_rank.sum() == 0:
        return None

    out: Dict[str, Any] = {
        "gm": rec.key.gm,
        "family": rec.key.family,
        "depth": rec.key.depth,
        "gibbs": rec.key.gibbs,
        "temperature": rec.key.temperature,
        "tag": rec.key.tag,
        "source": rec.source,
    }

    if valid_prob.sum() > 0:
        mean_p_pi = float(work.loc[valid_prob, "p_chosen_pi_num"].mean())
        mean_p_ref = float(work.loc[valid_prob, "p_chosen_ref_num"].mean())
        out["mean_pred_cp_gap_to_engine_best"] = float(work.loc[valid_prob, "pred_cp_gap_num"].mean())
        out["p_chosen_ratio_pi_over_ref"] = mean_p_pi / mean_p_ref if mean_p_ref > 0.0 else float("nan")
        if "entropy_pi_num" in work.columns:
            ent_valid = valid_prob & work["entropy_pi_num"].notna() & (work["entropy_pi_num"] > 0.0)
            if ent_valid.sum() > 0:
                out["prob_over_entropy"] = float(work.loc[ent_valid, "p_chosen_pi_num"].mean()) / float(work.loc[ent_valid, "entropy_pi_num"].mean())

    if valid_ent.sum() > 0:
        mean_ent_pi = float(work.loc[valid_ent, "entropy_pi_num"].mean())
        mean_ent_ref = float(work.loc[valid_ent, "entropy_ref_num"].mean())
        out["mean_pred_cp_gap_to_engine_best"] = out.get("mean_pred_cp_gap_to_engine_best", float(work.loc[valid_ent, "pred_cp_gap_num"].mean()))
        out["entropy_ratio_pi_over_ref"] = mean_ent_pi / mean_ent_ref if mean_ent_ref > 0.0 else float("nan")

    if valid_rank.sum() > 0:
        out["mean_reference_rank"] = float(work.loc[valid_rank, "rank_ref_num"].mean())

    return out


def build_engine_diagnostics_table(records: Sequence[RunRecord]) -> pd.DataFrame:
    rows = []
    for rec in records:
        row = compute_record_engine_diagnostics(rec)
        if row is not None:
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate_engine_diagnostics(
    diag_df: pd.DataFrame,
    *,
    group_cols: Sequence[str],
    value_cols: Sequence[str],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if diag_df.empty:
        return pd.DataFrame()
    grouped = diag_df.groupby(list(group_cols), dropna=False)
    for group_key, subdf in grouped:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        row = {col: val for col, val in zip(group_cols, group_key)}
        for value_col in value_cols:
            values = [float(v) for v in pd.to_numeric(subdf[value_col], errors="coerce").dropna().tolist()] if value_col in subdf.columns else []
            mean, lo, hi, n = mean_ci(values)
            row[f"{value_col}__mean"] = mean
            row[f"{value_col}__ci_lo"] = lo
            row[f"{value_col}__ci_hi"] = hi
            row[f"{value_col}__n_gms"] = n
        rows.append(row)
    return pd.DataFrame(rows)


def records_for_family_config(
    records: Sequence[RunRecord],
    *,
    family: str,
    depth: int,
    gibbs: bool,
    temperature: float,
) -> List[RunRecord]:
    return [
        rec
        for rec in records
        if rec.key.family == family
        and rec.key.depth == depth
        and rec.key.gibbs == gibbs
        and np.isclose(rec.key.temperature, temperature)
    ]


def selected_config_for_family(family: str) -> Dict[str, Any]:
    return dict(SELECTED_FAMILY_CONFIGS[family])


def resolve_selected_family_records(records: Sequence[RunRecord], family: str) -> List[RunRecord]:
    cfg = selected_config_for_family(family)
    return records_for_family_config(
        records,
        family=family,
        depth=int(cfg["depth"]),
        gibbs=bool(cfg["gibbs"]),
        temperature=float(cfg["temperature"]),
    )


def plot_best_family_opening_fingerprints(
    records: Sequence[RunRecord],
    selected_family_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    if selected_family_df.empty:
        return

    opening_specs = [
        ("ply0_white", "White first-move probability"),
        ("ply1_black", "Black reply probability"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6), constrained_layout=True, sharey=False)

    for ax, (opening_key, title) in zip(axes, opening_specs):
        family_probs: Dict[str, Dict[str, float]] = {}
        combined: Dict[str, float] = {}
        families_in_plot: List[str] = []

        for row in selected_family_df.itertuples(index=False):
            fam_records = records_for_family_config(
                records,
                family=str(row.family),
                depth=int(row.depth),
                gibbs=bool(row.gibbs),
                temperature=float(row.temperature),
            )
            gm_dists: List[Dict[str, float]] = []
            for rec in fam_records:
                dist = extract_opening_distribution(rec.summary, opening_key)
                if dist:
                    gm_dists.append(dist)
            if not gm_dists:
                continue
            fam_dist: Dict[str, float] = {}
            union_ucis = set().union(*(dist.keys() for dist in gm_dists))
            for uci in union_ucis:
                fam_dist[uci] = float(np.mean([dist.get(uci, 0.0) for dist in gm_dists]))
                combined[uci] = combined.get(uci, 0.0) + fam_dist[uci]
            family_probs[str(row.family)] = fam_dist
            families_in_plot.append(str(row.family))

        if not combined:
            ax.axis("off")
            continue

        top_ucis = [uci for uci, _ in sorted(combined.items(), key=lambda item: item[1], reverse=True)[:OPENING_TOP_K]]
        x = np.arange(len(top_ucis), dtype=float)
        n_fams = max(len(families_in_plot), 1)
        width = 0.82 / n_fams

        for idx, family in enumerate(families_in_plot):
            fam_dist = family_probs[family]
            offsets = x + (idx - (n_fams - 1) / 2.0) * width
            shares = [fam_dist.get(uci, 0.0) for uci in top_ucis]
            ax.bar(
                offsets,
                shares,
                width=width,
                color=FAMILY_COLORS[family],
                label=family_label(family),
                alpha=0.92,
            )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([opening_move_label(uci) for uci in top_ucis], rotation=20, ha="right")
        ax.set_ylabel("Share")

    add_legend_if_handles(axes[1], ncol=1, loc="best")
    fig.suptitle("Opening fingerprints of best-selected family configs", y=1.03)
    save_figure(fig, out_dir, "opening_fingerprints__best_family_configs")


def plot_family_opening_depth_sweep(records: Sequence[RunRecord], out_dir: Path, *, family: str) -> None:
    opening_specs = [
        ("ply0_white", "White first-move probability"),
        ("ply1_black", "Black reply probability"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6), constrained_layout=True, sharey=False)
    chosen_temp = BEST_TEMPS[family]

    for ax, (opening_key, title) in zip(axes, opening_specs):
        depth_dists: Dict[int, Dict[str, float]] = {}
        combined: Dict[str, float] = {}
        for depth in DEPTHS:
            fam_records = records_for_family_config(
                records,
                family=family,
                depth=depth,
                gibbs=True,
                temperature=chosen_temp if depth > 0 else chosen_temp,
            )
            if depth == 0 and not fam_records:
                fam_records = records_for_family_config(records, family=family, depth=0, gibbs=False, temperature=1.0)
            gm_dists = [extract_opening_distribution_from_record(rec, opening_key) for rec in fam_records]
            gm_dists = [dist for dist in gm_dists if dist]
            if not gm_dists:
                continue
            union_ucis = set().union(*(dist.keys() for dist in gm_dists))
            depth_dist = {uci: float(np.mean([dist.get(uci, 0.0) for dist in gm_dists])) for uci in union_ucis}
            depth_dists[depth] = depth_dist
            for uci, value in depth_dist.items():
                combined[uci] = combined.get(uci, 0.0) + value

        if not combined:
            ax.axis("off")
            continue

        top_ucis = [uci for uci, _ in sorted(combined.items(), key=lambda item: item[1], reverse=True)[:OPENING_TOP_K]]
        x = np.arange(len(top_ucis), dtype=float)
        shown_depths = [depth for depth in DEPTHS if depth in depth_dists]
        width = 0.82 / max(len(shown_depths), 1)
        for idx, depth in enumerate(shown_depths):
            offsets = x + (idx - (len(shown_depths) - 1) / 2.0) * width
            shares = [depth_dists[depth].get(uci, 0.0) for uci in top_ucis]
            ax.bar(
                offsets,
                shares,
                width=width,
                color=DEPTH_COLORS.get(depth, "#666666"),
                label=f"d={depth}",
                alpha=0.92,
            )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([opening_move_label(uci) for uci in top_ucis], rotation=20, ha="right")
        ax.set_ylabel("Share")

    add_legend_if_handles(axes[1], ncol=2, loc="best")
    fig.suptitle(f"{family_label(family)} opening distribution depth sweep", y=1.03)
    save_figure(fig, out_dir, f"opening_depth_sweep__{family}")


def plot_engine_ratio_depth_sweep(
    diag_df: pd.DataFrame,
    out_dir: Path,
    *,
    family: str,
    x_col: str,
    y_col: str,
    stem: str,
    y_label: str,
    x_label: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.2), constrained_layout=True, sharey=True)
    for ax, gibbs in zip(axes, [False, True]):
        sub = diag_df[(diag_df["family"] == family) & (diag_df["gibbs"] == gibbs)]
        if gibbs:
            sub = sub[np.isclose(sub["temperature"], BEST_TEMPS[family])]
        else:
            sub = sub[np.isclose(sub["temperature"], 1.0)]
        agg = aggregate_engine_diagnostics(
            sub,
            group_cols=["depth"],
            value_cols=[x_col, y_col],
        ).sort_values("depth")
        if agg.empty:
            ax.axis("off")
            continue
        xs = pd.to_numeric(agg[f"{x_col}__mean"], errors="coerce").to_numpy(dtype=float)
        ys = pd.to_numeric(agg[f"{y_col}__mean"], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(xs) & np.isfinite(ys)
        if not mask.any():
            ax.axis("off")
            continue
        xs = xs[mask]
        ys = ys[mask]
        depths = agg.loc[mask, "depth"].tolist()
        ax.plot(xs, ys, color=FAMILY_COLORS[family], marker="o")
        for x, y, depth in zip(xs, ys, depths):
            ax.annotate(f"{int(depth)}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=6.2)
        ax.set_title(f"{family_label(family)} — {'Gibbs' if gibbs else 'No Gibbs'}")
        ax.set_xlabel(x_label)
    axes[0].set_ylabel(y_label)
    if y_col in {"entropy_ratio_pi_over_ref", "p_chosen_ratio_pi_over_ref"}:
        for ax in axes:
            ax.axhline(1.0, linestyle=":", linewidth=1.0, color="gray", alpha=0.9)
    fig.suptitle(f"{family_label(family)} depth sweep diagnostics", y=1.03)
    save_figure(fig, out_dir, f"{stem}__{family}")


def plot_engine_ratio_best_family_scatter(
    diag_df: pd.DataFrame,
    selected_family_df: pd.DataFrame,
    out_dir: Path,
    *,
    x_col: str,
    y_col: str,
    stem: str,
    y_label: str,
    x_label: str,
) -> None:
    if selected_family_df.empty:
        return
    fig, ax = plt.subplots(1, 1, figsize=(4.9, 3.4), constrained_layout=True)
    for row in selected_family_df.itertuples(index=False):
        sub = diag_df[
            (diag_df["family"] == row.family)
            & (diag_df["depth"] == row.depth)
            & (diag_df["gibbs"] == row.gibbs)
            & np.isclose(diag_df["temperature"], row.temperature)
        ]
        agg = aggregate_engine_diagnostics(sub, group_cols=["family"], value_cols=[x_col, y_col])
        if agg.empty:
            continue
        x = float(agg.iloc[0][f"{x_col}__mean"])
        y = float(agg.iloc[0][f"{y_col}__mean"])
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        ax.scatter([x], [y], color=FAMILY_COLORS[row.family], s=34)
        ax.annotate(family_label(row.family), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=6.3)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if y_col in {"entropy_ratio_pi_over_ref", "p_chosen_ratio_pi_over_ref"}:
        ax.axhline(1.0, linestyle=":", linewidth=1.0, color="gray", alpha=0.9)
    save_figure(fig, out_dir, stem)


def export_depth_table(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    family: str,
    gibbs: bool,
    temperature: float,
    stem: str,
) -> None:
    metric_cols = PRIMARY_SWEEP_METRICS
    rows = []
    for depth in DEPTHS:
        sub = df[
            (df["family"] == family)
            & (df["depth"] == depth)
            & (df["gibbs"] == gibbs)
            & np.isclose(df["temperature"], temperature if depth > 0 or gibbs else 1.0)
        ]
        if sub.empty and depth == 0:
            sub = df[(df["family"] == family) & (df["depth"] == 0) & (df["gibbs"] == False) & np.isclose(df["temperature"], 1.0)]
        row = {"depth": depth}
        for metric_col in metric_cols:
            agg = aggregate_over_gms(sub, group_cols=["depth"], value_col=metric_col)
            if agg.empty:
                row[f"{metric_col}__mean"] = np.nan
                row[f"{metric_col}__ci_lo"] = np.nan
                row[f"{metric_col}__ci_hi"] = np.nan
            else:
                row[f"{metric_col}__mean"] = float(agg.iloc[0]["mean"])
                row[f"{metric_col}__ci_lo"] = float(agg.iloc[0]["ci_lo"])
                row[f"{metric_col}__ci_hi"] = float(agg.iloc[0]["ci_hi"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / f"{stem}.csv", index=False)


def export_selected_family_table(df: pd.DataFrame, selected_family_df: pd.DataFrame, out_dir: Path) -> None:
    metric_cols = PRIMARY_SWEEP_METRICS
    rows = []
    for row in selected_family_df.itertuples(index=False):
        sub = df[
            (df["family"] == row.family)
            & (df["depth"] == row.depth)
            & (df["gibbs"] == row.gibbs)
            & np.isclose(df["temperature"], row.temperature)
        ]
        out = {
            "family": row.family,
            "label": row.label,
            "depth": row.depth,
            "gibbs": row.gibbs,
            "temperature": row.temperature,
        }
        for metric_col in metric_cols:
            agg = aggregate_over_gms(sub, group_cols=["family"], value_col=metric_col)
            if agg.empty:
                out[f"{metric_col}__mean"] = np.nan
                out[f"{metric_col}__ci_lo"] = np.nan
                out[f"{metric_col}__ci_hi"] = np.nan
            else:
                out[f"{metric_col}__mean"] = float(agg.iloc[0]["mean"])
                out[f"{metric_col}__ci_lo"] = float(agg.iloc[0]["ci_lo"])
                out[f"{metric_col}__ci_hi"] = float(agg.iloc[0]["ci_hi"])
        rows.append(out)
    pd.DataFrame(rows).to_csv(out_dir / "selected_best_family_table.csv", index=False)


# ============================================================
# CLI
# ============================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate IEEE-CoG-quality plots for experiment3 depth-study validation results. "
            "Uses inference-conditioned p(chosen) for primary plots and reference-engine conditioning "
            "for rank / CP-gap plots."
        )
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        required=True,
        help="Path to final_experiments_for_paper/experiment3/depth_study_validation_results",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory where figures / csv exports will be written",
    )
    parser.add_argument(
        "--depth0-eval-root",
        type=Path,
        default=None,
        help=(
            "Optional experiment1 eval root used to synthesize depth=0 (no-Stockfish) runs, "
            "e.g. final_experiments_for_paper/experiment1/eval_results_twic. Off by default: "
            "the published CoG figures are depth>=2 only, so leaving this unset reproduces them "
            "exactly. See DEPTH0_METHOD_KEYS for the caveats before enabling it."
        ),
    )
    parser.add_argument(
        "--fixed-depth-for-temp-sweep",
        type=int,
        default=FIXED_DEPTH_FOR_TEMP_SWEEP,
        help="Depth to use for temperature sweeps (default: 10)",
    )
    parser.add_argument(
        "--gms",
        nargs="*",
        default=GM_ORDER,
        help="Subset of grandmasters to include (default: all 9)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_dir)

    records = discover_runs(args.eval_root, args.gms)
    if args.depth0_eval_root:
        records.extend(discover_depth0_runs(args.depth0_eval_root, args.gms))
    if not records:
        raise SystemExit("No matching experiment3 runs were discovered.")

    df = build_records_table(records)
    export_run_table(df, args.out_dir)
    export_best_temp_stub(args.out_dir)
    selected_family_df = export_selected_family_configs(args.out_dir)
    best_family_df = export_best_family_configs(df, args.out_dir, metric_col="p_chosen_cond_inference")
    engine_diag_df = build_engine_diagnostics_table(records)
    if not engine_diag_df.empty:
        engine_diag_df.to_csv(args.out_dir / "engine_ratio_depth_diagnostics.csv", index=False)

    # Primary paper figures.
    for metric_col in PRIMARY_SWEEP_METRICS:
        plot_family_depth_sweep(df, args.out_dir, metric_col=metric_col)
        plot_temp_sweep_fixed_depth(
            df,
            args.out_dir,
            fixed_depth=args.fixed_depth_for_temp_sweep,
            metric_col=metric_col,
        )
        plot_cross_family_best_temp_depth_comparison(df, args.out_dir, metric_col=metric_col)
    export_observed_best_temps(
        df,
        args.out_dir,
        fixed_depth=args.fixed_depth_for_temp_sweep,
        metric_col="p_chosen_cond_inference",
    )
    for family in FAMILY_ORDER:
        plot_family_temperature_detail(
            df,
            args.out_dir,
            family=family,
            fixed_depth=args.fixed_depth_for_temp_sweep,
            metric_col="p_chosen_cond_inference",
        )

    # Reference-engine conditioning figures.
    for family in FAMILY_ORDER:
        plot_reference_rank_conditioning(df, args.out_dir, family=family, bucket_kind="exact")
        plot_reference_rank_conditioning(df, args.out_dir, family=family, bucket_kind="leq")
        plot_reference_cp_gap_conditioning(df, args.out_dir, family=family)
        plot_family_opening_depth_sweep(records, args.out_dir, family=family)
    plot_best_family_opening_fingerprints(records, selected_family_df, args.out_dir)

    if not engine_diag_df.empty:
        for family in FAMILY_ORDER:
            plot_engine_ratio_depth_sweep(
                engine_diag_df,
                args.out_dir,
                family=family,
                x_col="mean_pred_cp_gap_to_engine_best",
                y_col="entropy_ratio_pi_over_ref",
                stem="entropy_ratio_vs_cp_gap_depth_sweep",
                y_label=r"Mean entropy ratio $\bar{H}_{\pi} / \bar{H}_{ref}$",
                x_label="Mean CP gap to engine best",
            )
            plot_engine_ratio_depth_sweep(
                engine_diag_df,
                args.out_dir,
                family=family,
                x_col="mean_pred_cp_gap_to_engine_best",
                y_col="p_chosen_ratio_pi_over_ref",
                stem="prob_ratio_vs_cp_gap_depth_sweep",
                y_label=r"Chosen-probability ratio $\bar{p}_{\pi} / \bar{p}_{ref}$",
                x_label="Mean CP gap to engine best",
            )
            plot_engine_ratio_depth_sweep(
                engine_diag_df,
                args.out_dir,
                family=family,
                x_col="mean_reference_rank",
                y_col="entropy_ratio_pi_over_ref",
                stem="entropy_ratio_vs_reference_rank_depth_sweep",
                y_label=r"Mean entropy ratio $\bar{H}_{\pi} / \bar{H}_{ref}$",
                x_label="Mean reference rank",
            )
            plot_engine_ratio_depth_sweep(
                engine_diag_df,
                args.out_dir,
                family=family,
                x_col="mean_reference_rank",
                y_col="p_chosen_ratio_pi_over_ref",
                stem="prob_ratio_vs_reference_rank_depth_sweep",
                y_label=r"Chosen-probability ratio $\bar{p}_{\pi} / \bar{p}_{ref}$",
                x_label="Mean reference rank",
            )

        plot_engine_ratio_best_family_scatter(
            engine_diag_df,
            selected_family_df,
            args.out_dir,
            x_col="mean_pred_cp_gap_to_engine_best",
            y_col="entropy_ratio_pi_over_ref",
            stem="best_family_entropy_ratio_vs_cp_gap",
            y_label=r"Mean entropy ratio $\bar{H}_{\pi} / \bar{H}_{ref}$",
            x_label="Mean CP gap to engine best",
        )
        plot_engine_ratio_best_family_scatter(
            engine_diag_df,
            selected_family_df,
            args.out_dir,
            x_col="mean_pred_cp_gap_to_engine_best",
            y_col="p_chosen_ratio_pi_over_ref",
            stem="best_family_prob_ratio_vs_cp_gap",
            y_label=r"Chosen-probability ratio $\bar{p}_{\pi} / \bar{p}_{ref}$",
            x_label="Mean CP gap to engine best",
        )
        plot_engine_ratio_best_family_scatter(
            engine_diag_df,
            selected_family_df,
            args.out_dir,
            x_col="mean_reference_rank",
            y_col="entropy_ratio_pi_over_ref",
            stem="best_family_entropy_ratio_vs_reference_rank",
            y_label=r"Mean entropy ratio $\bar{H}_{\pi} / \bar{H}_{ref}$",
            x_label="Mean reference rank",
        )
        plot_engine_ratio_best_family_scatter(
            engine_diag_df,
            selected_family_df,
            args.out_dir,
            x_col="mean_reference_rank",
            y_col="p_chosen_ratio_pi_over_ref",
            stem="best_family_prob_ratio_vs_reference_rank",
            y_label=r"Chosen-probability ratio $\bar{p}_{\pi} / \bar{p}_{ref}$",
            x_label="Mean reference rank",
        )

    export_depth_table(
        df,
        args.out_dir,
        family="sft_and_dpo_w_style_v3",
        gibbs=True,
        temperature=BEST_TEMPS["sft_and_dpo_w_style_v3"],
        stem="table_style_v3_depth0_to_12",
    )
    export_selected_family_table(df, selected_family_df, args.out_dir)

    print(f"[OK] Wrote figures to: {args.out_dir}")


if __name__ == "__main__":
    main()

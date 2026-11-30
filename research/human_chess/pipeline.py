"""One configuration from public source acquisition to validation-selected backtests."""

import csv
import importlib.metadata
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .data import digest, download, normalize
from .experiment import run_experiment, validate_folds
from .features import extract
from .policy import MaiaPolicy, enrich_policy


def run(config_path):
    config = json.loads(Path(config_path).read_text())
    validate_folds(config["folds"])
    for month in config["months"]:
        if not re.fullmatch(r"20\d{2}-(0[1-9]|1[0-2])", month):
            raise ValueError("Invalid archive month")
    if config.get("cohort_mode") != "retrospective":
        raise ValueError("Only explicit retrospective cohort mode is implemented")
    engine = Path(config["engine"]).resolve()
    if not engine.is_file():
        raise ValueError("Stockfish executable missing")
    sample = config.get("sampling", {})
    if any(sample.get(k, 1) < 1 for k in ("games_per_month", "positions_per_game")):
        raise ValueError("Sampling limits must be positive")
    if config.get("nodes", 0) < 10000:
        raise ValueError("Use at least 10000 nodes for this pipeline")
    if config.get("format") not in ("classical", "rapid", "blitz", "bullet", None):
        raise ValueError("Invalid format")
    if config["folds"][0]["train_before"] <= "2023-11-30":
        raise ValueError("Corpus must follow policy training range")
    cohort = Path(config["cohort"]).resolve()
    with cohort.open() as f:
        people = list(csv.DictReader(f))
    if not people or len({p["fide_id"] for p in people}) != len(people):
        raise ValueError("Empty or duplicate cohort")
    out = Path(config["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(config.get("raw", "data/raw")).resolve()
    raw.mkdir(parents=True, exist_ok=True)
    paths = []
    for month in config["months"]:
        path = raw / (month + ".pgn.zst")
        sidecar = path.with_suffix(path.suffix + ".source.json")
        if not (path.exists() and sidecar.exists()):
            download(
                "https://database.lichess.org/broadcast/lichess_db_broadcast_" + month + ".pgn.zst",
                path,
                "CC-BY-SA-4.0",
            )
        elif json.loads(sidecar.read_text())["sha256"] != digest(path):
            raise ValueError(f"Cached source changed: {path}")
        paths.append(path)
    print("Acquired and verified archives", flush=True)
    normalized = out / "normalized"
    previous = normalized / "ingest.json"
    ingest = None
    if (
        previous.exists()
        and (normalized / "games.jsonl").exists()
        and (normalized / "coverage.csv").exists()
    ):
        candidate = json.loads(previous.read_text())
        if (
            candidate.get("cohort_sha256") == digest(cohort)
            and candidate.get("inputs") == [dict(path=str(p), sha256=digest(p)) for p in paths]
            and candidate.get("games_sha256") == digest(normalized / "games.jsonl")
            and candidate.get("coverage_sha256") == digest(normalized / "coverage.csv")
        ):
            ingest = candidate
    if ingest is None:
        ingest = normalize(paths, cohort, normalized)
    print("Normalized cohort games", ingest["counts"].get("accepted", 0), flush=True)
    generated = extract(
        out / "normalized/games.jsonl",
        cohort,
        engine,
        out / "features",
        nodes=config["nodes"],
        min_ply=sample.get("min_ply", 16),
        max_per_game=sample.get("positions_per_game"),
        max_games_per_month=sample.get("games_per_month"),
        seed=sample.get("seed", 42),
        date_from=config.get("date_from"),
        date_until=config.get("date_until"),
        format_filter=config.get("format"),
        control_overrides=config.get("time_control_overrides", {}),
    )
    print("Generated engine decisions", generated["positions"], flush=True)
    policy = MaiaPolicy(
        config.get("checkpoint_dir", "data/checkpoints/maia2"),
        config.get("policy_kind", "rapid"),
        config.get("device", "cpu"),
    )
    enriched = out / "features/decisions-human.jsonl"
    policy_info = enrich_policy(out / "features/decisions.jsonl", enriched, policy)
    del policy
    print("Human policy attached", flush=True)
    report = run_experiment(
        enriched,
        config["folds"],
        out / "evaluation",
        config.get("epochs", 20),
        config.get("min_profile_games", 3),
    )
    manifest = dict(
        created_at=datetime.now(timezone.utc).isoformat(),
        config=config,
        config_sha256=digest(config_path),
        cohort_sha256=digest(cohort),
        cohort_dates=sorted({p["as_of"] for p in people}),
        ingest=ingest,
        engine=generated,
        policy=policy_info,
        packages={
            p: importlib.metadata.version(p)
            for p in ("chess", "numpy", "torch", "maia2", "zstandard")
        },
        report_sha256=digest(out / "evaluation/report.json"),
    )
    (out / "run.json").write_text(json.dumps(manifest, indent=2))
    # Human-readable result contains no raw game data; original records remain local.
    lines = [
        "# Human chess benchmark",
        "",
        f"Cohort: {len(people)} players; retrospective selection.",
        f"Usable games: {ingest['counts'].get('accepted', 0)}. Sampled decisions: {generated['positions']}.",
        "",
        "| Model | Test moves | Top-1 | Top-3 | NLL | Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, m in report["aggregate"].items():
        lines.append(
            f"| {mode} | {m['n']} | {m['top1']:.1%} | {m['top3']:.1%} | {m['nll']:.3f} | {m['brier']:.3f} |"
        )
    lines += [
        "",
        f"Personal vs hybrid top-1 lift 95% game-bootstrap interval: {report['personal_vs_hybrid_top1_ci']}",
        "",
        "## Limits",
        "",
        *["- " + s for s in report["cautions"]],
        "- Outcome forecasts are an independent small baseline; inspect each fold before interpreting them.",
        "- Zero-coverage players and sampled games are documented in normalized/coverage.csv and run.json.",
        "- Source archives retain CC BY-SA 4.0; no source files or model checkpoints are redistributed.",
    ]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    return dict(
        out=str(out), report=str(out / "evaluation/report.json"), summary=str(out / "RESULTS.md")
    )

"""Freeze a documented pre-match bundle with targeted personal style profiles."""

import copy
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import digest
from .experiment import features, prior
from .features import extract
from .history import prior_form
from .model import softmax
from .policy import MaiaPolicy, enrich_policy
from .timecontrol import classify_control

PLAYERS = {"46616543": "Gukesh D", "14205483": "Sindarov, Javokhir"}
CONTROLS = {
    "GCT: Super Chess Classic Romania 2026": "40/5400:1800+30",
    "Norway Chess 2026 | Open": "40/7200:0+10",
    "Chennai Grand Masters 2026": "5400+30",
    "46th FIDE Chess Olympiad Samarkand 2026 | Open | Matches 1-12": "40/5400:1800+30",
}


def prepare_match(run_dir, audit_path, output, cutoff="2026-11-30"):
    run_dir = Path(run_dir)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "bundle.json").exists():
        raise ValueError("Bundle already frozen; use a new output directory")
    manifest = json.loads((run_dir / "run.json").read_text())
    config = manifest["config"]
    audit = json.loads(Path(audit_path).read_text())
    games = [json.loads(s) for s in (run_dir / "normalized/games.jsonl").open()]
    games = [g for g in games if g["date"] < cutoff]
    forms = prior_form(games + [dict(date=cutoff, players=list(PLAYERS), headers={})])
    selected = []
    sources = {}
    for original in games:
        if not set(original["players"]) & set(PLAYERS):
            continue
        g = copy.deepcopy(original)
        h = g["headers"]
        event = h.get("BroadcastName", "")
        control = h.get("TimeControl", "")
        control = config.get("time_control_overrides", {}).get(control, control)
        if classify_control(control) == "unknown" and event in CONTROLS:
            evidence = audit.get(event, {})
            if (
                evidence.get("metadata", {}).get("tour", {}).get("info", {}).get("fideTC")
                != "standard"
            ):
                raise ValueError("Missing standard-event metadata evidence: " + event)
            control = CONTROLS[event]
            sources[event] = dict(
                source=evidence["source"],
                time_control=control,
                metadata=evidence["metadata"]["tour"]["info"],
            )
        if classify_control(control) != "classical":
            continue
        h["OriginalTimeControl"] = h.get("TimeControl", "")
        h["TimeControl"] = control
        selected.append(g)
    counts = Counter(pid for g in selected for pid in g["players"] if pid in PLAYERS)
    if any(counts[pid] < 3 for pid in PLAYERS):
        raise ValueError("Insufficient verified classical games for both players")
    with (out / "target-games.jsonl").open("w") as f:
        for g in selected:
            f.write(json.dumps(g) + "\n")
    cohort = []
    with open(config["cohort"]) as src:
        cohort = [r for r in csv.DictReader(src) if r["fide_id"] in PLAYERS]
    with (out / "cohort.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(cohort[0]))
        writer.writeheader()
        writer.writerows(cohort)
    engine = Path(config["engine"]).resolve()
    if digest(engine) != manifest["engine"]["binary_sha256"]:
        raise ValueError("Engine fingerprint changed")
    extract(
        out / "target-games.jsonl",
        out / "cohort.csv",
        engine,
        out / "features",
        nodes=config["nodes"],
        min_ply=16,
        max_per_game=12,
        seed=42,
    )
    rows = [json.loads(s) for s in (out / "features/decisions.jsonl").open()]
    for r in rows:
        r["historical_form"] = forms.get((r["date"], r["player"]), dict(residual=0.0, games=0))
    # Preserve the full-corpus form state, not just the sampled profile decisions.
    with (out / "features/decisions.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    policy = MaiaPolicy(
        config["checkpoint_dir"], config.get("policy_kind", "rapid"), config.get("device", "cpu")
    )
    enrich_policy(out / "features/decisions.jsonl", out / "features/target-human.jsonl", policy)
    if policy.metadata["checkpoint_sha256"] != manifest["policy"]["policy"]["checkpoint_sha256"]:
        raise ValueError("Policy fingerprint changed")
    data = [json.loads(s) for s in (out / "features/target-human.jsonl").open()]
    folder = run_dir / "evaluation" / f"fold-{len(config['folds'])}"
    models = json.loads((folder / "models.json").read_text())
    rng = np.random.default_rng(42)
    for mode in ("personal", "clock", "form"):
        model = models[mode]
        model["profiles"] = {}
        for pid in PLAYERS:
            profile = np.zeros(12)
            player_rows = [r for r in data if r["player"] == pid]
            prepared = [(r, features(r, mode), prior(r)) for r in player_rows]
            for epoch in range(25):
                for idx in rng.permutation(len(prepared)):
                    r, x, base = prepared[idx]
                    logits = base + x @ np.array(model["weights"]) + x[:, 2:14] @ profile
                    error = softmax(logits)
                    error[r["moves"].index(r["target"])] -= 1
                    profile -= (
                        0.004
                        / (1 + epoch / 10)
                        * (np.clip(x[:, 2:14].T @ error, -5, 5) + model["penalty"] * profile)
                    )
            model["profiles"][pid] = profile.tolist()
    model_path = out / "models.json"
    model_path.write_text(json.dumps(models))
    outcome = json.loads((folder / "report.json").read_text())["outcome"]
    bundle = dict(
        created_at=datetime.now(timezone.utc).isoformat(),
        cutoff=cutoff,
        models_sha256=digest(model_path),
        engine_path=str(engine),
        engine_sha256=digest(engine),
        nodes=config["nodes"],
        checkpoint_dir=str(Path(config["checkpoint_dir"]).resolve()),
        policy=policy.metadata,
        outcome=outcome,
        players={r["fide_id"]: dict(name=r["name"], rating=int(r["rating"])) for r in cohort},
        form={pid: forms[(cutoff, pid)] for pid in PLAYERS},
        game_counts=dict(counts),
        decisions=len(data),
        historical_sources=sources,
        target_data_sha256=digest(out / "features/target-human.jsonl"),
        base_run_sha256=digest(run_dir / "run.json"),
        models_cutoff="Shared weights and calibration frozen from pilot; target profiles updated on verified pre-match classical games only.",
        source="https://lichess.org/api/stream/broadcast/round/b0ACq4LF.pgn?comments=false&clocks=true",
        round_id="b0ACq4LF",
        expected_round="6.1",
        expected_white="46616543",
        expected_black="14205483",
        scheduled_start="2026-11-30T14:00:00+00:00",
        time_control="40/7200:1800+30",
        time_control_source="https://www.fide.com/salesforce-fide-world-championship-match-2026-schedule-format-and-prize-fund-confirmed/",
        caveats=[
            "Public feed may be delayed; timestamps prove feed-relative prediction only.",
            "Source PGN dates and Game6 control disagree with event metadata; use explicit round, start and official control.",
            "One match cannot establish a statistically reliable personalization gain.",
        ],
    )
    (out / "bundle.json").write_text(json.dumps(bundle, indent=2))
    return dict(
        out=str(out),
        games=dict(counts),
        decisions=len(data),
        bundle_sha256=digest(out / "bundle.json"),
    )


def freeze_recent_form(
    bundle_dir, tournament_json, match_pgn, base_games, output, expected_games=5
):
    """Update only form using completed prior rounds with schedule-derived dates."""
    import io
    import shutil
    from datetime import datetime, timezone

    import chess.pgn

    root = Path(bundle_dir)
    out = Path(output)
    if out.exists():
        raise ValueError("Use a new final bundle directory")
    bundle = json.loads((root / "bundle.json").read_text())
    schedule = json.loads(Path(tournament_json).read_text())
    rounds = {r["name"].rsplit(" ", 1)[-1]: r for r in schedule["rounds"]}
    history = [json.loads(s) for s in open(base_games)]
    history = [g for g in history if g["date"] < bundle["cutoff"]]
    source = io.StringIO(Path(match_pgn).read_text())
    completed = []
    seen = set()
    while (game := chess.pgn.read_game(source)) is not None:
        h = game.headers
        number = h.get("Round", "").split(".")[0]
        if number not in {str(n) for n in range(1, expected_games + 1)} or h.get("Result") not in [
            "1-0",
            "0-1",
            "1/2-1/2",
        ]:
            continue
        if (
            game.errors
            or number in seen
            or {h.get("WhiteFideId"), h.get("BlackFideId")} != set(bundle["players"])
        ):
            raise ValueError("Invalid or duplicate prior match game")
        when = (
            datetime.fromtimestamp(rounds[number]["startsAt"] / 1000, timezone.utc)
            .date()
            .isoformat()
        )
        if when >= bundle["cutoff"]:
            raise ValueError("Prior round is not before model cutoff")
        seen.add(number)
        completed.append(
            dict(
                id="world-championship-game-" + number,
                date=when,
                players=[h["WhiteFideId"], h["BlackFideId"]],
                headers=dict(h),
                date_source="Lichess round startsAt",
                original_pgn_date=h.get("Date"),
            )
        )
    if len(completed) != expected_games:
        raise ValueError("Incomplete prior-round history")
    history.extend(completed)
    forms = prior_form(
        history + [dict(date=bundle["cutoff"], players=list(bundle["players"]), headers={})]
    )
    bundle["form"] = {pid: forms[(bundle["cutoff"], pid)] for pid in bundle["players"]}
    bundle["prior_match_games"] = completed
    bundle["parent_bundle_sha256"] = digest(root / "bundle.json")
    bundle["form_sources"] = {str(p): digest(p) for p in [tournament_json, match_pgn, base_games]}
    bundle["created_at"] = datetime.now(timezone.utc).isoformat()
    out.mkdir(parents=True)
    shutil.copyfile(root / "models.json", out / "models.json")
    (out / "bundle.json").write_text(json.dumps(bundle, indent=2))
    return dict(
        out=str(out), bundle_sha256=digest(out / "bundle.json"), completed_games=len(completed)
    )

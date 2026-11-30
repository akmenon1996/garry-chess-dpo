"""Isolated, full-probability CPU audits of pinned Toby Standard and Allie 2.1."""

import argparse
import hashlib
import importlib
import json
import os
import resource
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import requests

from .challenger_metrics import paired_compare, score, summarize
from .challenger_policies import align_distribution, prefix_board

TOBY_COMMIT = "30d7f143fff8df6089eacb56e9301f57466f84af"
ALLIE_COMMIT = "53e4de8fe256ffe8734a5ff1cb334854c4e1cdf4"
ALLIE_MODEL = "d2545701ff5af46a51ac947911844f779b355a08"


def fetch(url, path, sha):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
        return path
    h = hashlib.sha256()
    temporary = path.with_suffix(".partial")
    with requests.get(
        url, stream=True, timeout=(20, 90), headers={"User-Agent": "Mozilla/5.0 HumanChessLab/1"}
    ) as r:
        r.raise_for_status()
        with temporary.open("wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                h.update(chunk)
                f.write(chunk)
    if h.hexdigest() != sha:
        temporary.unlink()
        raise ValueError("Artifact fingerprint differs")
    temporary.replace(path)
    return path


class TobyStandard:
    def __init__(self, cache):
        archive = fetch(
            f"https://codeload.github.com/Yosha87/Toby/tar.gz/{TOBY_COMMIT}",
            cache / "source.tar.gz",
            "d6ac6aeaf998c66c80135daa15f4029ededbfae0f8c606ca3a8b278adf965148",
        )
        root = cache / "source"
        with tarfile.open(archive) as t:
            t.extractall(root, filter="data")
        root = next(root.iterdir())
        package = fetch(
            "https://toby.tribychess.org/Toby-linux-light-2.0-2026-11-22.zip",
            cache / "toby.zip",
            "79a0de9d25b2b9f4909d78b15075be5b536ea94f72bbf4fe6f980d89943295ea",
        )
        with zipfile.ZipFile(package) as z:
            weight = next(n for n in z.namelist() if n.endswith("/nets/toby2_b.pt"))
            raw = z.read(weight)
            if (
                hashlib.sha256(raw).hexdigest()
                != "3219cfc6f01bcd218441f67466475f27b05174fd462c40c8a4053d9753a1b281"
            ):
                raise ValueError("Toby weights changed")
            (root / "nets/toby2_b.pt").write_bytes(raw)
            sf = next(n for n in z.namelist() if n.endswith("/stockfish/stockfish"))
            binary = cache / "stockfish"
            binary.write_bytes(z.read(sf))
            binary.chmod(0o755)
        sys.path.insert(0, str(root))
        self.toby = importlib.import_module("toby2")
        saved = sys.stdout
        try:
            self.uci = importlib.import_module("toby_uci")
        finally:
            sys.stdout = saved
        self.uci.SF_PATH = str(binary.resolve())
        self.config = self.toby.load_config(root / "nets/toby2_standard.json")
        self.net = self.toby.Toby2Net(
            self.config["network"]["path"], device="cpu", dtype="fp32", threads=2
        )
        self.engine = self.uci.StockfishCalc(fixed_threads=1)
        self.search = self.toby.Toby2Search(
            self.net, self.engine, None, 150000, 250000, cand_pass="masked"
        )

    def probabilities(self, position, moves):
        board = prefix_board(position)
        side = board.turn
        a = position["white_elo"] if side else position["black_elo"]
        b = position["black_elo"] if side else position["white_elo"]
        inputs = self.net.side_inputs(None, None, None, None, "classical", "otb")
        r = self.search.run(board, a, b, inputs, source="Network", values=True)
        if r is None:
            raise ValueError("Incomplete Toby result")
        logp, _ = self.toby.blunder_penalty(
            r["logp"], r["legal"], r["values"], a, "classical", self.config["blunder_penalty"]
        )
        return align_distribution(
            board, moves, dict(zip(r["legal"], np.exp(logp).tolist(), strict=True))
        )

    def close(self):
        self.engine.quit()


class Allie:
    def __init__(self, cache):
        cache.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(cache).free < 22_000_000_000:
            raise RuntimeError("InsufficientDiskForAllie")
        mem = Path("/proc/meminfo")
        if mem.exists():
            available = (
                int(
                    next(
                        line.split()[1]
                        for line in mem.read_text().splitlines()
                        if line.startswith("MemAvailable:")
                    )
                )
                * 1024
            )
            if available < 12 * 1024**3:
                raise RuntimeError("InsufficientRAMForAllie")
        os.environ["HF_HUB_CACHE"] = str(cache.resolve())
        from allie.lichess.api import Allie as NativeAllie

        self.model = NativeAllie.from_pretrained(
            "yimingzhang/allie-2.1",
            revision=ALLIE_MODEL,
            device="cpu",
            int8=True,
            backend="rust",
            threads=2,
        )

    def probabilities(self, position, moves):
        board = prefix_board(position)
        import chess

        if position["initial_fen"] != chess.STARTING_FEN:
            raise ValueError("Allie requires standard-start history")
        p = self.model.predict(
            position["prefix"],
            white_elo=position["white_elo"],
            black_elo=position["black_elo"],
            time_control=None,
            clocks=None,
        )
        return align_distribution(board, moves, p)

    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["toby", "allie"], required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--corpus-sha", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=176)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not 1 <= args.limit <= 256:
        parser.error("Limit must be in 1..256")
    raw = Path(args.corpus).read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.corpus_sha:
        raise ValueError("Corpus changed")
    rows = json.loads(raw)[: args.limit]
    records = []
    baseline = []
    policy = None
    started = time.monotonic()
    try:
        policy = (TobyStandard if args.model == "toby" else Allie)(out / "cache")
        for i, row in enumerate(rows):
            tick = time.monotonic()
            p = policy.probabilities(row["position"], row["moves"])
            elapsed = time.monotonic() - tick
            r = {k: row[k] for k in ["game_id", "date", "player", "ply", "phase"]}
            r["target"] = row["target"]
            baseline.append(dict(r, **score(row["moves"], row["human"], row["target"])))
            records.append(
                dict(
                    r,
                    moves=row["moves"],
                    probabilities=p,
                    target=row["target"],
                    seconds=elapsed,
                    **score(row["moves"], p, row["target"]),
                )
            )
            if (i + 1) % 16 == 0:
                print(json.dumps(dict(model=args.model, completed=i + 1)), flush=True)
        report = dict(
            status="completed",
            model=args.model,
            metrics=summarize(records),
            baseline=summarize(baseline),
            comparison=paired_compare(baseline, records),
            corpus_sha256=args.corpus_sha,
            source_commit=TOBY_COMMIT if args.model == "toby" else ALLIE_COMMIT,
            model_revision=ALLIE_MODEL if args.model == "allie" else "toby2_b.pt",
            elapsed_seconds=time.monotonic() - started,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            latency=dict(
                p50=float(np.median([r["seconds"] for r in records])),
                p95=float(np.quantile([r["seconds"] for r in records], 0.95)),
            ),
            qualification="Retrospective diagnostic comparison; external training overlap not independently ruled out.",
            protocol=("Toby Standard: full legal probabilities; prefix and raw FIDE ratings; classical OTB known; base/increment/clocks unknown." if args.model=="toby" else "Allie native int8: full legal probabilities; prefix and raw FIDE ratings; time control/clocks unknown; no explicit venue argument."),
        )
    except Exception as error:
        report = dict(
            status="failed",
            model=args.model,
            error=type(error).__name__,
            detail=str(error)[:300],
            completed=len(records),
            elapsed_seconds=time.monotonic() - started,
        )
        raise
    finally:
        if policy:
            policy.close()
        (out / "report.json").write_text(json.dumps(report, indent=2))
        (out / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    print(json.dumps(report))


if __name__ == "__main__":
    main()

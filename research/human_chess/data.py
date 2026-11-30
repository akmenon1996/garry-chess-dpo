"""Source-preserving acquisition, identity resolution and PGN normalization."""

import csv
import hashlib
import io
import json
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import chess.pgn
import zstandard


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, destination, license_name):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "HumanChessResearch/0.1"})
    with urllib.request.urlopen(req, timeout=60) as response, partial.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
    partial.replace(path)
    manifest = dict(
        url=url,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        sha256=digest(path),
        license=license_name,
    )
    path.with_suffix(path.suffix + ".source.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def cohort(xml_zip, output, as_of, top=200):
    """Use an explicit dated STANDARD FIDE list; never infer a historical ranking."""
    datetime.strptime(as_of, "%Y-%m-%d")
    with zipfile.ZipFile(xml_zip) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".xml")]
        if len(names) != 1:
            raise ValueError("Expected exactly one XML rating list")
        with archive.open(names[0]) as f:
            players = []
            for _, el in ET.iterparse(f, events=("end",)):
                if el.tag != "player":
                    continue
                p = {c.tag: c.text or "" for c in el}
                if p.get("rating", "").isdigit() and "i" not in p.get("flag", "").lower():
                    players.append(p)
                el.clear()
    if len(players) < top:
        raise ValueError("Rating list has fewer active players than requested; check XML schema")
    players.sort(key=lambda p: (-int(p["rating"]), p["fideid"]))
    with open(output, "w") as f:
        w = csv.DictWriter(f, fieldnames=["fide_id", "name", "rating", "rank", "as_of"])
        w.writeheader()
        for rank, p in enumerate(players[:top], 1):
            w.writerow(
                dict(
                    fide_id=p["fideid"], name=p["name"], rating=p["rating"], rank=rank, as_of=as_of
                )
            )
    Path(str(output) + ".source.json").write_text(
        json.dumps(
            dict(
                input_sha256=digest(xml_zip), as_of=as_of, top=top, selection="active standard open"
            ),
            indent=2,
        )
    )


@contextmanager
def pgn_text(path):
    with open(path, "rb") as raw:
        if str(path).endswith(".zst"):
            with zstandard.ZstdDecompressor().stream_reader(raw) as reader:
                with io.TextIOWrapper(reader, encoding="utf-8-sig") as text:
                    yield text
        else:
            with io.TextIOWrapper(raw, encoding="utf-8-sig") as text:
                yield text


def normalize(paths, cohort_csv, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    people = {p["fide_id"]: p for p in csv.DictReader(open(cohort_csv))}
    coverage = {pid: dict(p, games=0, decisions=0, clock_decisions=0) for pid, p in people.items()}
    counts, seen = Counter(), set()

    class CohortBuilder(chess.pgn.GameBuilder):
        def end_headers(self):
            ids = [self.game.headers.get(k, "") for k in ("WhiteFideId", "BlackFideId")]
            if not any(pid in people for pid in ids) or self.game.headers.get(
                "Variant", "Standard"
            ) not in ("Standard", "Chess"):
                return chess.pgn.SKIP
            return None

        def handle_error(self, error):
            # Preserve errors for rejection counts without logging every unrelated record.
            self.game.errors.append(error)

    with (out / "games.jsonl").open("w") as dest:
        for path in paths:
            with pgn_text(path) as f:
                while (g := chess.pgn.read_game(f, Visitor=CohortBuilder)) is not None:
                    counts["read"] += 1
                    ids = [g.headers.get(k, "") for k in ("WhiteFideId", "BlackFideId")]
                    if not any(pid in people for pid in ids):
                        continue
                    if g.errors or g.headers.get("Variant", "Standard") not in (
                        "Standard",
                        "Chess",
                    ):
                        counts["invalid_or_variant"] += 1
                        continue
                    date = g.headers.get("UTCDate", g.headers.get("Date", "")).replace(".", "-")
                    try:
                        datetime.strptime(date, "%Y-%m-%d")
                    except ValueError:
                        counts["unknown_date"] += 1
                        continue
                    moves = [n.move.uci() for n in g.mainline()]
                    if not moves or g.headers.get("Result") not in ("1-0", "0-1", "1/2-1/2"):
                        counts["unfinished_or_empty"] += 1
                        continue
                    start = g.board()
                    if not start.is_valid():
                        counts["invalid_start"] += 1
                        continue
                    identity = [
                        date,
                        ids,
                        [g.headers.get("White"), g.headers.get("Black")],
                        start.fen(),
                        moves,
                    ]
                    gid = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
                    if gid in seen:
                        counts["duplicate"] += 1
                        continue
                    seen.add(gid)
                    clocks = [n.clock() for n in g.mainline()]
                    row = dict(
                        id=gid,
                        date=date,
                        players=ids,
                        headers=dict(g.headers),
                        fen=start.fen(),
                        moves=moves,
                        clocks=clocks,
                        source=str(path),
                    )
                    dest.write(json.dumps(row) + "\n")
                    counts["accepted"] += 1
                    for side, pid in enumerate(ids):
                        if pid in coverage:
                            c = coverage[pid]
                            c["games"] += 1
                            offset = side if start.turn == chess.WHITE else 1 - side
                            c["decisions"] += len(moves[offset::2])
                            c["clock_decisions"] += sum(x is not None for x in clocks[offset::2])
    with (out / "coverage.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(coverage.values())).keys()))
        w.writeheader()
        w.writerows(coverage.values())
    manifest = dict(
        counts=counts,
        inputs=[dict(path=str(p), sha256=digest(p)) for p in paths],
        cohort_sha256=digest(cohort_csv),
        cohort_dates=sorted({p["as_of"] for p in people.values()}),
        games_sha256=digest(out / "games.jsonl"),
        coverage_sha256=digest(out / "coverage.csv"),
    )
    (out / "ingest.json").write_text(json.dumps(manifest, indent=2))
    return manifest

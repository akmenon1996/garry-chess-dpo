"""Sourced repertoire and match facts, frozen strictly before the target game."""

import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path

import chess

from .timecontrol import classify_control


def position_key(fen, prefix):
    return hashlib.sha256(json.dumps([fen, prefix], separators=(",", ":")).encode()).hexdigest()


def source_url(game):
    url = game.get("headers", {}).get("GameURL", "")
    if url.startswith("https://lichess.org/"):
        return url
    name = Path(str(game.get("source", ""))).name
    if len(name) == 15 and name.endswith(".pgn.zst"):
        return "https://database.lichess.org/broadcast/lichess_db_broadcast_" + name
    return "https://database.lichess.org/#broadcasts"


def result_for(game, player):
    result = game["headers"]["Result"]
    if result == "1/2-1/2":
        return "draw"
    white = game["players"][0] == player
    return "win" if (result == "1-0") == white else "loss"


def recent_window(games, window):
    ordered = sorted(games, key=lambda g: (g["date"], g["id"]), reverse=True)
    if len(ordered) <= window:
        return ordered
    boundary = ordered[window - 1]["date"]
    return [g for g in ordered if g["date"] >= boundary]  # Never invent within-day ordering.


def build(records, players, cutoff, window=20, match_games=None, sources=None):
    date.fromisoformat(cutoff)
    accepted = {}
    excluded = Counter()
    for raw in records:
        try:
            date.fromisoformat(raw["date"])
            if raw["date"] >= cutoff:
                excluded["on_or_after_cutoff"] += 1
                continue
            if raw["headers"].get("Result") not in ["1-0", "0-1", "1/2-1/2"]:
                excluded["unfinished"] += 1
                continue
            if classify_control(raw["headers"].get("TimeControl", "")) != "classical":
                excluded["non_classical_or_unknown"] += 1
                continue
            if raw["fen"] != chess.STARTING_FEN or not raw["moves"]:
                excluded["incomplete_start"] += 1
                continue
            if not any(p in players for p in raw["players"]):
                continue
            cursor = chess.Board(raw["fen"])
            for move in raw["moves"]:
                cursor.push_uci(move)
            identity = hashlib.sha256(
                json.dumps(
                    [raw["date"], raw["players"], raw["fen"], raw["moves"]], sort_keys=True
                ).encode()
            ).hexdigest()
            if identity in accepted:
                excluded["duplicate"] += 1
                continue
            accepted[identity] = dict(raw, id=identity)
        except (KeyError, ValueError, TypeError):
            excluded["invalid"] += 1
    games = list(accepted.values())
    profiles = {}
    for player, info in players.items():
        own = [g for g in games if player in g["players"]]
        recent = recent_window(own, 5)
        profile = dict(
            name=info["name"],
            recent_results=dict(Counter(result_for(g, player) for g in recent)),
            recent_n=len(recent),
            recent_games=[],
            colors={},
        )
        for g in sorted(own, key=lambda g: (g["date"], g["id"]), reverse=True):
            profile["recent_games"].append(
                dict(
                    id=g["id"],
                    date=g["date"],
                    color="white" if g["players"][0] == player else "black",
                    opponent=g["headers"].get(
                        "Black" if g["players"][0] == player else "White", "Opponent"
                    ),
                    result=result_for(g, player),
                    first_move=g["moves"][0],
                    url=source_url(g),
                    round=g["headers"].get("Round"),
                    match=bool(g.get("match")),
                    event=g["headers"].get("Event"),
                )
            )
        for color, index in [("white", 0), ("black", 1)]:
            chosen = recent_window([g for g in own if g["players"][index] == player], window)
            positions = {}
            for g in chosen:
                board = chess.Board(g["fen"])
                outcome = result_for(g, player)
                for ply, uci in enumerate(g["moves"][:30]):
                    if bool(board.turn) == (index == 0):
                        key = position_key(g["fen"], g["moves"][:ply])
                        slot = positions.setdefault(key, dict(n=0, moves={}, ply=ply))
                        slot["n"] += 1
                        entry = slot["moves"].setdefault(
                            uci, dict(n=0, win=0, draw=0, loss=0, examples=[])
                        )
                        entry["n"] += 1
                        entry[outcome] += 1
                        if len(entry["examples"]) < 4:
                            entry["examples"].append(
                                dict(id=g["id"], date=g["date"], url=source_url(g))
                            )
                    board.push_uci(uci)
            profile["colors"][color] = dict(
                n=len(chosen),
                requested_window=window,
                positions=positions,
                date_from=min((g["date"] for g in chosen), default=None),
                date_to=max((g["date"] for g in chosen), default=None),
            )
        profiles[player] = profile
    match = []
    for g in match_games or []:
        if g["date"] < cutoff and g["headers"].get("Result") in ["1-0", "0-1", "1/2-1/2"]:
            match.append(
                dict(
                    date=g["date"],
                    round=g["headers"].get("Round"),
                    players=g["players"],
                    result=g["headers"]["Result"],
                    url=source_url(g),
                )
            )
    return dict(
        schema_version=1,
        cutoff=cutoff,
        profiles=profiles,
        match_games=sorted(match, key=lambda g: (g["date"], g["round"] or "")),
        sources=sources or [],
        coverage=dict(
            accepted_games=len(games),
            excluded=dict(excluded),
            description="Available sourced classical games, not a complete career database. Windows include every game on a tied boundary date.",
        ),
    )


def points_text(n):
    return str(int(n)) if n == int(n) else str(n)


def lookup(artifact, snapshot, bundle, own_clock=None):
    if not artifact:
        return None
    if artifact["cutoff"] > bundle["cutoff"]:
        raise ValueError("Human history extends beyond frozen cutoff")
    board = chess.Board(snapshot["fen"])
    for move in snapshot["moves"]:
        board.push_uci(move)
    player = bundle["expected_white"] if board.turn else bundle["expected_black"]
    opponent = bundle["expected_black"] if board.turn else bundle["expected_white"]
    profile = artifact["profiles"].get(player)
    if not profile:
        return None
    color = "white" if board.turn else "black"
    sample = profile["colors"][color]
    name = profile["name"].split(",")[0]
    if name == "Gukesh D":
        name = "Gukesh"
    own = sample["positions"].get(position_key(snapshot["fen"], snapshot["moves"]))
    common = []
    facts_by_move = {}

    def fact(id, text, source="player_history", examples=None, inference=False):
        return dict(id=id, text=text, source=source, sources=examples or [], inference=inference)

    match = artifact.get("match_games", [])
    scores = {p: 0.0 for p in [player, opponent]}
    for g in match:
        if set(g["players"]) != {player, opponent}:
            continue
        for p in scores:
            scores[p] += (
                0.5
                if g["result"] == "1/2-1/2"
                else float((g["result"] == "1-0") == (g["players"][0] == p))
            )
    last = next((g for g in reversed(match) if set(g["players"]) == {player, opponent}), None)
    lost_last = False
    if last:
        lost_last = last["result"] != "1/2-1/2" and (
            (last["result"] == "1-0") != (last["players"][0] == player)
        )
        won_last = last["result"] != "1/2-1/2" and not lost_last
        number = (last.get("round") or "?").split(".")[0]
        state = (
            "trails"
            if scores[player] < scores[opponent]
            else "leads"
            if scores[player] > scores[opponent]
            else "is level at"
        )
        text = f"{name} {'lost' if lost_last else 'won' if won_last else 'drew'} Game {number} and {state} {points_text(scores[player])}–{points_text(scores[opponent])} in the match."
        common.append(
            fact(
                "match_situation", text, "match_context", [dict(url=last["url"], date=last["date"])]
            )
        )
    if own_clock is not None and own_clock < 300:
        common.append(
            fact(
                "clock_context",
                f"The last broadcast clock reading gives {name} {int(own_clock) // 60} minutes {int(own_clock) % 60} seconds.",
                "clock",
            )
        )
    for move in board.legal_moves:
        uci = move.uci()
        san = board.san(move)
        specific = []
        count = (
            own["moves"].get(uci, dict(n=0, win=0, draw=0, loss=0, examples=[])) if own else None
        )
        if own and own["n"]:
            n = own["n"]
            played = count["n"]
            prefix = "opened with" if not snapshot["moves"] else "chosen"
            text = f"{name} has {prefix} {san} in {played} of {n if snapshot['moves'] else sample['n']} {('recorded classical games with White' if not snapshot['moves'] else 'recorded games with this move order')}"
            if played:
                text += f"; those games ended with {count['win']} wins, {count['draw']} draws and {count['loss']} losses."
            else:
                text += " in this sample."
            specific.append(fact("personal_repertoire", text, examples=count["examples"]))
            if played and lost_last and played / n >= 0.25:
                specific.append(
                    fact(
                        "familiar_after_loss",
                        f"After that loss, {name} may lean on a familiar choice like {san}.",
                        "context_inference",
                        count["examples"],
                        True,
                    )
                )
        if not snapshot["moves"]:
            recent_white = next((g for g in profile["recent_games"] if g["color"] == "white"), None)
            if recent_white and recent_white["first_move"] == uci:
                ending = {"win": "won", "draw": "drew", "loss": "lost"}[recent_white["result"]]
                specific.append(
                    fact(
                        "recent_same_choice",
                        f"It would repeat {name}’s first move from {('Game ' + recent_white['round'].split('.')[0]) if recent_white.get('match') else recent_white['date']}, a game he {ending}.",
                        examples=[dict(url=recent_white["url"], date=recent_white["date"])],
                    )
                )
        other = artifact["profiles"].get(opponent)
        if other:
            reply = other["colors"]["black" if board.turn else "white"]["positions"].get(
                position_key(snapshot["fen"], snapshot["moves"] + [uci])
            )
            if reply and reply["n"] >= 3:
                answer, stats = max(reply["moves"].items(), key=lambda item: item[1]["n"])
                after = board.copy()
                after.push(move)
                other_name = other["name"].split(",")[0]
                specific.append(
                    fact(
                        "opponent_response",
                        f"In this line, {other_name} most often met {san} with {after.san(chess.Move.from_uci(answer))} in this sample: {stats['n']} of {reply['n']} recorded games.",
                        examples=stats["examples"],
                    )
                )
        if not own:
            recent = profile["recent_results"]
            n = profile["recent_n"]
            if n:
                specific.append(
                    fact(
                        "recent_results",
                        f"{name}’s {n} most recent recorded classical games produced {recent.get('win', 0)} wins, {recent.get('draw', 0)} draws and {recent.get('loss', 0)} losses.",
                    )
                )
        ordered = (
            [f for f in specific if not f["inference"]][:2]
            + common
            + [f for f in specific if f["inference"]]
            + [f for f in specific if f["id"] == "opponent_response"]
        )
        facts_by_move[uci] = list({f["id"]: f for f in ordered}.values())
    return dict(
        player_id=player,
        name=name,
        color=color,
        facts=facts_by_move,
        cutoff=artifact["cutoff"],
        sample=dict(
            n=sample["n"],
            requested_window=sample["requested_window"],
            date_from=sample["date_from"],
            date_to=sample["date_to"],
        ),
        coverage=artifact["coverage"]["description"],
        dataset_url=artifact.get("publication_url"),
        match_score=scores,
        caveat="Counts describe the available classical sample. Game results do not establish that an opening caused the result; psychological interpretations are conditional.",
    )


def main():
    import argparse
    import datetime

    import chess.pgn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", action="append", default=[])
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--match-pgn")
    parser.add_argument("--schedule")
    parser.add_argument("--out", required=True)
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()
    if bool(args.match_pgn) != bool(args.schedule):
        parser.error("Match PGN and schedule must be supplied together")
    if not 1 <= args.window <= 100:
        parser.error("Window must be in 1..100")
    bundle = json.loads(Path(args.bundle).read_text())
    records = []
    sources = []
    matched_games = []
    for path in args.games:
        records += [
            json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
        ]
        sources.append(
            dict(
                source="normalized historical game records",
                sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            )
        )
    if args.match_pgn:
        rounds = json.loads(Path(args.schedule).read_text())["rounds"]
        dates = {
            r["id"]: datetime.datetime.fromtimestamp(r["startsAt"] / 1000, datetime.UTC)
            .date()
            .isoformat()
            for r in rounds
            if r.get("startsAt")
        }
        with Path(args.match_pgn).open() as stream:
            while (g := chess.pgn.read_game(stream)) is not None:
                rid = g.headers.get("BroadcastURL", "").rstrip("/").split("/")[-1]
                if g.errors or rid not in dates or g.headers.get("Result") == "*":
                    continue
                matched_games.append(
                    dict(
                        id="match-" + rid,
                        date=dates[rid],
                        players=[g.headers["WhiteFideId"], g.headers["BlackFideId"]],
                        fen=g.board().fen(),
                        moves=[m.uci() for m in g.mainline_moves()],
                        match=True,
                        headers=dict(g.headers, TimeControl=bundle["time_control"]),
                    )
                )
        records += matched_games
        sources.append(
            dict(
                source="official match PGN; dates from round startsAt",
                sha256=hashlib.sha256(Path(args.match_pgn).read_bytes()).hexdigest(),
            )
        )
    artifact = build(
        records, bundle["players"], bundle["cutoff"], args.window, matched_games, sources
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, separators=(",", ":")) + "\n")
    print(
        json.dumps(
            dict(
                bytes=out.stat().st_size,
                sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                coverage=artifact["coverage"],
            )
        )
    )


if __name__ == "__main__":
    main()

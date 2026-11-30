"""Independent, interruptible engine searches; immutable forecasts are never rewritten."""

import threading
import time
from datetime import UTC, datetime

import chess
import chess.engine


def options(board, infos, forecast):
    probabilities = dict(
        zip(forecast["moves"], forecast["forecasts"][forecast["primary_model"]], strict=True)
    )
    ranks = {u: i + 1 for i, u in enumerate(sorted(probabilities, key=lambda u: -probabilities[u]))}
    result = []
    for item in sorted(infos, key=lambda v: v.get("multipv", 1)):
        if not item.get("pv") or "score" not in item:
            continue
        current = board.copy()
        pv = []
        for move in item["pv"][:10]:
            if move not in current.legal_moves:
                break
            step = dict(uci=move.uci(), san=current.san(move))
            current.push(move)
            step["fen"] = current.fen()
            pv.append(step)
        if not pv:
            continue
        score = item["score"].white()
        uci = pv[0]["uci"]
        if any(o["uci"] == uci for o in result):
            continue
        result.append(
            dict(
                uci=uci,
                san=pv[0]["san"],
                pv=pv,
                white_cp=score.score(),
                white_mate=score.mate(),
                depth=item.get("depth"),
                nodes=item.get("nodes"),
                human_probability=float(probabilities[uci]),
                human_rank=ranks[uci],
                legal_move_count=len(probabilities),
                human_model=forecast["primary_model"],
            )
        )
    return result


class EngineWorker:
    BUDGETS = [(1_000_000, 1.0), (5_000_000, 3.0), (20_000_000, 8.0), (60_000_000, 20.0)]

    def __init__(self, path, ledger, stop, mode="live", budgets=None):
        self.path = path
        self.ledger = ledger
        self.stop = stop
        self.mode = mode
        self.budgets = budgets or self.BUDGETS
        self.condition = threading.Condition()
        self.tasks = {}
        self.active = None
        self.current = None
        self.closing = False
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def set_current(self, key):
        with self.condition:
            self.current = key
            if self.active and self.active[0] != key:
                self.interrupt_active()
            self.condition.notify_all()

    def submit(self, snapshot, forecast, prediction_seq):
        with self.condition:
            if prediction_seq not in self.tasks:
                if len(self.tasks) >= 256:
                    self.ledger.append(
                        "analysis_error", error="AnalysisQueueFull", prediction_seq=prediction_seq
                    )
                    return
                committed = {
                    e["analysis_seq"]
                    for e in self.ledger.events
                    if e["kind"] == "analysis_committed"
                }
                previous = [
                    e["data"]
                    for e in self.ledger.events
                    if e["kind"] == "analysis"
                    and e["seq"] in committed
                    and e.get("prediction_seq") == prediction_seq
                    and e.get("data", {}).get("search")
                ]
                latest = previous[-1] if previous else None
                prior_search = latest["search"] if latest else {}
                stage = max(
                    0, prior_search.get("stage", 0) - int(prior_search.get("interrupted", False))
                )
                self.tasks[prediction_seq] = dict(
                    snapshot=snapshot,
                    forecast=forecast,
                    stage=stage,
                    version=prior_search.get("version", 0),
                    previous=latest["engine_options"][0] if latest else None,
                    game=object(),
                    complete=stage >= len(self.budgets),
                )
            if self.active and self.active[0] != self.current:
                self.interrupt_active()
            self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closing = True
            if self.active:
                self.interrupt_active()
            self.condition.notify_all()
        self.thread.join(timeout=5)

    def interrupt_active(self):
        """Optional engine failure must never escape into the feed collector."""
        if self.active:
            self.active[2]["preempted"] = True
            try:
                self.active[1].stop()
            except Exception:
                self.active = None

    def run(self):
        try:
            with chess.engine.SimpleEngine.popen_uci(self.path, timeout=10) as engine:
                engine.configure({"Threads": 1, "Hash": 128})
                while not self.stop.is_set() and not self.closing:
                    with self.condition:
                        pending = [(seq, t) for seq, t in self.tasks.items() if not t["complete"]]
                        if not pending:
                            self.condition.wait(0.2)
                            continue
                        seq, task = max(
                            pending,
                            key=lambda v: (
                                v[1]["forecast"]["key"] == self.current,
                                v[1]["forecast"]["ply"],
                            ),
                        )
                    self.search(engine, seq, task)
        except Exception as error:
            with self.condition:
                task = self.active[2] if self.active else None
                self.active = None
            self.ledger.append(
                "analysis_error",
                error=type(error).__name__,
                prediction_seq=next(
                    (seq for seq, value in self.tasks.items() if value is task), None
                ),
            )

    def search(self, engine, seq, task):
        s = task["snapshot"]
        f = task["forecast"]
        board = chess.Board(s["fen"])
        for uci in s["moves"]:
            board.push_uci(uci)
        nodes, seconds = self.budgets[task["stage"]]
        started = time.monotonic()
        collected = {}
        iterations = {}
        multipv = min(5, board.legal_moves.count())
        interrupted = False
        with engine.analysis(
            board,
            chess.engine.Limit(nodes=nodes, time=seconds),
            multipv=multipv,
            game=task["game"],
        ) as search:
            with self.condition:
                task["preempted"] = False
                self.active = (f["key"], search, task)
            for info in search:
                if (
                    info.get("pv")
                    and "score" in info
                    and not info.get("lowerbound")
                    and not info.get("upperbound")
                ):
                    collected[info.get("multipv", 1)] = info
                    iterations.setdefault(info.get("depth", 0), {})[info.get("multipv", 1)] = info
                with self.condition:
                    priority_waiting = any(
                        not t["complete"] and t["forecast"]["key"] == self.current and t is not task
                        for t in self.tasks.values()
                    )
                    if (
                        self.stop.is_set()
                        or self.closing
                        or (f["key"] != self.current and priority_waiting)
                    ):
                        interrupted = True
                        search.stop()
            with self.condition:
                self.active = None
        interrupted = interrupted or task.pop("preempted", False)
        complete = [d for d, vs in iterations.items() if len(vs) == multipv]
        coherent = iterations[max(complete)] if complete else collected
        values = options(board, list(coherent.values()), f)
        if values:
            task["version"] += 1
            previous = task["previous"]
            now = values[0]
            # Whether the analysis finished before reveal is determined from receipt events,
            # not from the eventual game score or future engine continuation.
            after = any(
                e["kind"] == "snapshot"
                and e["fen"] == s["fen"]
                and len(e["moves"]) > f["ply"]
                and e["moves"][: f["ply"]] == s["moves"]
                for e in list(self.ledger.events)
            )
            changed = previous is not None and (
                previous["uci"] != now["uci"]
                or previous.get("white_mate") != now.get("white_mate")
                or abs((previous.get("white_cp") or 0) - (now.get("white_cp") or 0)) >= 15
            )
            data = dict(
                key=f["key"],
                ply=f["ply"],
                engine_options=values,
                engine_budget=dict(nodes=nodes, seconds=seconds),
                search=dict(
                    version=task["version"],
                    stage=task["stage"] + 1,
                    total_stages=len(self.budgets),
                    elapsed_seconds=time.monotonic() - started,
                    finished_at=datetime.now(UTC).isoformat(),
                    after_reveal=after,
                    interrupted=interrupted,
                    changed=changed,
                    previous_best=previous["san"] if previous else None,
                    status="deeper_search_pending"
                    if task["stage"] < len(self.budgets) - 1 or interrupted
                    else "budget_complete",
                    caveat="Budgeted analysis, not proof of best play; historical updates do not change the committed forecast.",
                ),
            )
            event = self.ledger.append("analysis", mode=self.mode, prediction_seq=seq, data=data)
            self.ledger.append("analysis_committed", analysis_seq=event["seq"])
            task["previous"] = now
        if not interrupted:
            task["stage"] += 1
        task["complete"] = task["stage"] >= len(self.budgets)

"""Score exact prefixes of continuation lines committed before the feed reveal."""

from collections import defaultdict

HORIZONS = (2, 3, 5)


def committed_rollouts(events):
    analyses = {
        event["seq"]: event
        for event in events
        if event["kind"] == "analysis" and event["data"].get("lines")
    }
    result = defaultdict(list)
    for commit in events:
        if commit["kind"] != "analysis_committed":
            continue
        analysis = analyses.get(commit["analysis_seq"])
        if analysis and analysis["session"] == commit["session"] and analysis["seq"] < commit["seq"]:
            result[analysis["prediction_seq"]].append((analysis, commit))
    return result


def timely_lines(rollouts, prediction_commit, reveal):
    for analysis, commit in rollouts:
        if (
            commit["session"] == reveal["session"]
            and analysis["seq"] > prediction_commit["seq"]
            and prediction_commit["time_ns"] <= commit["time_ns"] < reveal["received_ns"]
        ):
            return [[step["uci"] for step in line["steps"]] for line in analysis["data"]["lines"]]
    return []


def add_window(summary, observed, lines):
    for length in HORIZONS:
        if len(observed) < length:
            continue
        count = summary.setdefault(str(length), dict(windows=0, scored=0, first=0, any=0))
        count["windows"] += 1
        if not any(len(line) >= length for line in lines):
            continue
        target = observed[:length]
        count["scored"] += 1
        count["first"] += int(lines[0][:length] == target)
        count["any"] += int(any(line[:length] == target for line in lines))

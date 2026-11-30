"""Start the frozen recorder once, detached, with macOS idle-sleep prevention."""

import fcntl
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .data import digest


def launch(bundle_dir, output, expected_sha, max_seconds=32400):
    bundle = Path(bundle_dir).resolve()
    out = Path(output).resolve()
    if digest(bundle / "bundle.json") != expected_sha:
        raise ValueError("Frozen bundle fingerprint changed")
    config = json.loads((bundle / "bundle.json").read_text())
    if datetime.now(timezone.utc) < datetime.fromisoformat(config["created_at"]):
        raise ValueError("System clock precedes bundle creation")
    if datetime.now(timezone.utc) > datetime.fromisoformat(config["scheduled_start"]) + timedelta(
        hours=10
    ):
        raise ValueError("Match launch window has passed; use a new explicit setup")
    out.mkdir(parents=True, exist_ok=True)
    # Prevent duplicate scheduler starts without touching an active recorder.
    with (out / "launch.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = out / "process.json"
        if state_path.exists():
            existing_state = json.loads(state_path.read_text())
            if existing_state.get("bundle_sha256") != expected_sha:
                raise ValueError("Output directory belongs to a different bundle")
            try:
                os.kill(existing_state["pid"], 0)
                return dict(status="already_running", output=str(out), pid=existing_state["pid"])
            except ProcessLookupError:
                pass
        event_path = out / "events.jsonl"
        if event_path.exists():
            with event_path.open("a") as existing:
                try:
                    fcntl.flock(existing.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return dict(status="already_running", output=str(out))
        command = [
            sys.executable,
            "-m",
            "human_chess",
            "live",
            str(bundle),
            "--out",
            str(out),
            "--max-seconds",
            str(max_seconds),
        ]
        if sys.platform == "darwin":
            command = ["/usr/bin/caffeinate", "-i", *command]
        with (out / "process.log").open("a") as log:
            process = subprocess.Popen(
                command,
                cwd=str(Path(__file__).resolve().parents[1]),
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        state = dict(
            status="launched",
            pid=process.pid,
            output=str(out),
            bundle_sha256=expected_sha,
            at=datetime.now(timezone.utc).isoformat(),
            command=command,
        )
        (out / "process.json").write_text(json.dumps(state, indent=2))
        return state

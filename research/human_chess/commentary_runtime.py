"""Pinned optional CPU language model, isolated from the match predictor."""

import argparse
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

import requests

from .hosted import verified_download


def start(config):
    root = Path(config["directory"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "llama.tar.gz"
    model = root / "commentary.gguf"
    verified_download(config["runtime_url"], archive, config["runtime_sha256"])
    verified_download(config["model_url"], model, config["model_sha256"])
    binary_dir = root / "runtime"
    binary_dir.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(binary_dir, filter="data")
    binaries = list(binary_dir.rglob("llama-server"))
    if len(binaries) != 1:
        raise ValueError("Missing unique llama-server")
    executable = binaries[0]
    executable.chmod(0o755)
    libraries = list(binary_dir.rglob("libllama.so*")) + list(binary_dir.rglob("libggml.so*"))
    env = dict(
        {
            k: v
            for k, v in os.environ.items()
            if k not in {"MONGODB_URI", "CHESS_PUBLISH_TOKEN"} and not k.startswith("ATLAS_")
        },
        LD_LIBRARY_PATH=":".join(dict.fromkeys(str(p.parent) for p in libraries)),
    )
    log = (root / "server.log").open("a")
    process = subprocess.Popen(
        [
            str(executable),
            "-m",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            "8769",
            "-c",
            "8192",
            "-np",
            "1",
            "-t",
            "1",
            "-tb",
            "1",
            "-ngl",
            "0",
            "--jinja",
        ],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    log.close()
    try:
        for _ in range(80):
            if process.poll() is not None:
                raise RuntimeError("Commentary runtime exited")
            try:
                if requests.get("http://127.0.0.1:8769/health", timeout=1).status_code == 200:
                    return process
            except requests.RequestException:
                pass
            time.sleep(0.5)
        raise TimeoutError("Commentary runtime startup timed out")
    except Exception:
        process.terminate()
        process.wait(timeout=10)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("Child command required")
    process = None
    try:
        try:
            process = start(json.loads(Path(args.config).read_text()))
            os.environ["CHESS_COMMENTARY_URL"] = "http://127.0.0.1:8769"
            print(
                json.dumps(dict(commentary_runtime="ready", model="Qwen3.5-0.8B-Q4_0")), flush=True
            )
        except (
            OSError,
            ValueError,
            RuntimeError,
            TimeoutError,
            requests.RequestException,
        ) as error:
            os.environ.pop("CHESS_COMMENTARY_URL", None)
            print(
                json.dumps(
                    dict(
                        commentary_runtime="unavailable",
                        error=type(error).__name__,
                        fallback="verified position facts",
                    )
                ),
                flush=True,
            )
        return subprocess.call(command)
    finally:
        if process:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    raise SystemExit(main())

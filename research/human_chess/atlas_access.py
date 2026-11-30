"""Temporarily allow this hosted runner's IP, never a public CIDR range."""

import argparse
import ipaddress
import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

import requests
from requests.auth import HTTPDigestAuth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("Child command required")
    public = os.environ.get("ATLAS_PUBLIC_KEY")
    private = os.environ.get("ATLAS_PRIVATE_KEY")
    project = os.environ.get("ATLAS_PROJECT_ID")
    owned = False
    url = None
    auth = None
    try:
        if public and private and project:
            try:
                response = requests.get("https://api.ipify.org", timeout=10)
                response.raise_for_status()
                ip = str(ipaddress.ip_address(response.text.strip()))
                if not ipaddress.ip_address(ip).is_global:
                    raise ValueError("Global runner IP required")
                auth = HTTPDigestAuth(public, private)
                base = (
                    "https://cloud.mongodb.com/api/atlas/v2/groups/"
                    + quote(project, safe="")
                    + "/accessList"
                )
                url = base + "/" + quote(ip, safe="")
                headers = {"Accept": "application/vnd.atlas.2025-03-12+json"}
                existing = requests.get(url, auth=auth, headers=headers, timeout=15)
                if existing.status_code == 404:
                    expires = (datetime.now(UTC) + timedelta(hours=10)).isoformat(
                        timespec="seconds"
                    )
                    response = requests.post(
                        base,
                        auth=auth,
                        headers=headers,
                        json=[
                            dict(
                                ipAddress=ip,
                                comment="Human Chess Lab job "
                                + os.environ.get("GITHUB_RUN_ID", "manual"),
                                deleteAfterDate=expires,
                            )
                        ],
                        timeout=15,
                    )
                    response.raise_for_status()
                    owned = True
                else:
                    existing.raise_for_status()
                print(
                    json.dumps(dict(atlas_network="runner_ip_allowed", temporary=owned)), flush=True
                )
            except (ValueError, requests.RequestException) as error:
                print(
                    json.dumps(
                        dict(
                            atlas_network="not_configured",
                            error=type(error).__name__,
                            fallback="durable R2 checkpoint",
                        )
                    ),
                    flush=True,
                )
        elif os.environ.get("MONGODB_URI"):
            print(
                json.dumps(
                    dict(atlas_network="scoped_api_keys_required", fallback="durable R2 checkpoint")
                ),
                flush=True,
            )
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ["ATLAS_PUBLIC_KEY", "ATLAS_PRIVATE_KEY"]
        }
        return subprocess.call(command, env=env)
    finally:
        if owned:
            try:
                r = requests.delete(
                    url,
                    auth=auth,
                    headers={"Accept": "application/vnd.atlas.2025-03-12+json"},
                    timeout=15,
                )
                r.raise_for_status()
                print(json.dumps(dict(atlas_network="temporary_entry_removed")), flush=True)
            except requests.RequestException:
                print(json.dumps(dict(atlas_network="cleanup_deferred_to_expiry")), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

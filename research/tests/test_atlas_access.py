import json
from types import SimpleNamespace

from human_chess.atlas_access import main


def test_runner_access_is_one_ip_expires_and_is_removed(monkeypatch, capsys):
    monkeypatch.setenv("ATLAS_PUBLIC_KEY", "test-public")
    monkeypatch.setenv("ATLAS_PRIVATE_KEY", "test-private")
    monkeypatch.setenv("ATLAS_PROJECT_ID", "project")
    monkeypatch.setattr("sys.argv", ["atlas_access", "--", "python", "child"])
    requests = []

    def get(url, **kwargs):
        return SimpleNamespace(
            text="8.8.8.8",
            status_code=200 if "ipify" in url else 404,
            raise_for_status=lambda: None,
        )

    def post(url, **kwargs):
        requests.append(kwargs["json"][0])
        return SimpleNamespace(raise_for_status=lambda: None)

    deleted = []
    monkeypatch.setattr("human_chess.atlas_access.requests.get", get)
    monkeypatch.setattr("human_chess.atlas_access.requests.post", post)
    monkeypatch.setattr(
        "human_chess.atlas_access.requests.delete",
        lambda url, **k: (deleted.append(url) or SimpleNamespace(raise_for_status=lambda: None)),
    )

    def child(command, env):
        assert command == ["python", "child"]
        assert "ATLAS_PRIVATE_KEY" not in env and "ATLAS_PUBLIC_KEY" not in env
        return 0

    monkeypatch.setattr("human_chess.atlas_access.subprocess.call", child)
    assert main() == 0
    assert requests[0]["ipAddress"] == "8.8.8.8" and "cidrBlock" not in requests[0]
    assert requests[0]["deleteAfterDate"] and len(deleted) == 1
    assert "test-private" not in capsys.readouterr().out


def test_missing_network_keys_does_not_stop_recording(monkeypatch, capsys):
    for key in ["ATLAS_PUBLIC_KEY", "ATLAS_PRIVATE_KEY"]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MONGODB_URI", "test-only-not-a-real-uri")
    monkeypatch.setattr("sys.argv", ["atlas_access", "--", "python", "child"])
    monkeypatch.setattr("human_chess.atlas_access.subprocess.call", lambda command, env: 0)
    assert main() == 0
    output = capsys.readouterr().out
    assert json.loads(output)["atlas_network"] == "scoped_api_keys_required"
    assert "test-only-not-a-real-uri" not in output

from collections import namedtuple

import pytest
from human_chess.external_benchmark import Allie


def test_allie_disk_guard_creates_cache_and_fails_before_loading_weights(tmp_path, monkeypatch):
    disk = namedtuple("Disk", "total used free")
    monkeypatch.setattr(
        "human_chess.external_benchmark.shutil.disk_usage", lambda p: disk(100, 100, 0)
    )
    destination = tmp_path / "new-cache"
    with pytest.raises(RuntimeError, match="InsufficientDiskForAllie"):
        Allie(destination)
    assert destination.is_dir()

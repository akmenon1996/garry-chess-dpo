import json

import pytest
from human_chess.pipeline import run


def config(tmp_path):
    return dict(
        months=["2026-01"],
        cohort_mode="retrospective",
        nodes=10000,
        engine=str(tmp_path / "missing"),
        folds=[dict(train_before="2026-02-01", test_from="2026-03-01", test_before="2026-04-01")],
    )


def test_invalid_config_rejected_before_download(tmp_path):
    c = config(tmp_path)
    c["months"] = ["../../etc"]
    p = tmp_path / "config.json"
    p.write_text(json.dumps(c))
    with pytest.raises(ValueError, match="archive month"):
        run(p)


def test_missing_engine_rejected_before_download(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(json.dumps(config(tmp_path)))
    with pytest.raises(ValueError, match="Stockfish"):
        run(p)

from __future__ import annotations

import json

import pytest

from tacit_agent.config import load_json


def test_load_json_expands_explicit_environment_markers(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TACIT_TEST_ROOT", "D:/portable-data")
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "path": "${env:TACIT_TEST_ROOT}/runs",
                "seed_marker": "${seed}",
            }
        ),
        encoding="utf-8",
    )

    loaded = load_json(config_path)

    assert loaded["path"] == "D:/portable-data/runs"
    assert loaded["seed_marker"] == "${seed}"


def test_load_json_reads_nearest_local_env(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("TACIT_TEST_LOCAL_ROOT", raising=False)
    (tmp_path / ".env").write_text(
        "TACIT_TEST_LOCAL_ROOT=D:/local-root\n", encoding="utf-8"
    )
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "config.json"
    config_path.write_text(
        json.dumps({"path": "${env:TACIT_TEST_LOCAL_ROOT}/cache"}),
        encoding="utf-8",
    )

    assert load_json(config_path)["path"] == "D:/local-root/cache"


def test_load_json_rejects_missing_environment_marker(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("TACIT_TEST_MISSING", raising=False)
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"path": "${env:TACIT_TEST_MISSING}/cache"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="TACIT_TEST_MISSING"):
        load_json(config_path)

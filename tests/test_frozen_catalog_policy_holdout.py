from __future__ import annotations

import pytest

from scripts.evaluate_frozen_catalog_policy_holdout import (
    _family_config,
    _validate_manifest,
)


def _manifest() -> dict[str, object]:
    return {
        "action_generator": {"entrypoint": "package:Generator", "params": {}},
        "algorithm_commit": "abc123",
        "base_config": "base.json",
        "bootstrap": {},
        "common_override": {},
        "failure_rule": "retain failures",
        "families": [
            {
                "id": "one",
                "portfolio_url": "https://example.test/one.zip",
                "primary_rank_feature": "one_primary",
                "secondary_rank_feature": "one_secondary",
            },
            {
                "id": "two",
                "portfolio_url": "https://example.test/two.zip",
                "primary_rank_feature": "two_primary",
                "secondary_rank_feature": "two_secondary",
            },
        ],
        "family_selection_rule": "all families",
        "frozen_paths": ["src/tacit_agent"],
        "minimum_annualized_difference": {
            "candidate-minus-baseline-policy": 0.005,
            "candidate-minus-market-beta": 0.005,
        },
        "output_dir": "output",
        "policy_id": "candidate",
        "baseline_policy_id": "baseline",
        "primary_endpoint": "equal-weight returns",
        "project": "holdout",
        "seeds": [7],
    }


def test_validate_manifest_accepts_policy_holdout() -> None:
    _validate_manifest(_manifest())


def test_validate_manifest_rejects_duplicate_policy_ids() -> None:
    manifest = _manifest()
    manifest["baseline_policy_id"] = manifest["policy_id"]
    with pytest.raises(ValueError, match="differ"):
        _validate_manifest(manifest)


def test_validate_manifest_requires_both_coordinates() -> None:
    manifest = _manifest()
    manifest["families"][0].pop("primary_rank_feature")
    with pytest.raises(ValueError, match="primary_rank_feature"):
        _validate_manifest(manifest)


def test_family_config_deep_merges_policy_override(tmp_path) -> None:
    base_path = tmp_path / "base.json"
    manifest_path = tmp_path / "manifest.json"
    base_path.write_text(
        '{"common": {"policies": [{"id": "candidate", "plugin": {"params": {"a": 1}}}, {"id": "baseline", "plugin": {"params": {"b": 2}}}], "data_provider": {"params": {}}, "actions": []}, "analysis": {"report_metrics": []}}',
        encoding="utf-8",
    )
    manifest = _manifest()
    manifest["base_config"] = "base.json"
    manifest["policy_id"] = "candidate"
    manifest["baseline_policy_id"] = "baseline"
    manifest["candidate_policy_override"] = {
        "plugin": {"params": {"gate": 0.75}}
    }
    manifest_path.write_text("{}", encoding="utf-8")
    config = _family_config(manifest_path, manifest, manifest["families"][0])
    params = {
        item["id"]: item["plugin"]["params"]
        for item in config["common"]["policies"]
    }
    assert params["candidate"] == {"a": 1, "gate": 0.75}
    assert params["baseline"] == {"b": 2}

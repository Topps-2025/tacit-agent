from __future__ import annotations

import pytest

from scripts.evaluate_frozen_catalog_holdout import _validate_manifest


def _manifest() -> dict[str, object]:
    return {
        "action_generator": {"entrypoint": "package:Generator", "params": {}},
        "algorithm_commit": "abc123",
        "base_config": "base.json",
        "base_scenario": "base",
        "bootstrap": {},
        "common_override": {},
        "failure_rule": "retain failures",
        "families": [
            {
                "id": "one",
                "portfolio_url": "https://example.test/one.zip",
                "secondary_rank_feature": "one_rank",
            },
            {
                "id": "two",
                "portfolio_url": "https://example.test/two.zip",
                "secondary_rank_feature": "two_rank",
            },
        ],
        "family_selection_rule": "all families",
        "frozen_paths": ["src/tacit_agent"],
        "generated_scenario": "generated",
        "minimum_annualized_difference": {
            "generated-minus-base-catalog": 0.005,
            "generated-minus-market-beta": 0.005,
        },
        "output_dir": "output",
        "policy_id": "policy",
        "primary_endpoint": "equal-weight returns",
        "project": "holdout",
        "seeds": [7],
    }


def test_validate_manifest_accepts_catalog_holdout() -> None:
    _validate_manifest(_manifest())


def test_validate_manifest_rejects_duplicate_family_ids() -> None:
    manifest = _manifest()
    manifest["families"] = [
        {
            "id": "same",
            "portfolio_url": "https://example.test/one.zip",
            "secondary_rank_feature": "one_rank",
        },
        {
            "id": "same",
            "portfolio_url": "https://example.test/two.zip",
            "secondary_rank_feature": "two_rank",
        },
    ]
    with pytest.raises(ValueError, match="unique"):
        _validate_manifest(manifest)


def test_validate_manifest_rejects_missing_family_source() -> None:
    manifest = _manifest()
    manifest["families"][0].pop("portfolio_url")
    with pytest.raises(ValueError, match="portfolio_url"):
        _validate_manifest(manifest)


def test_validate_manifest_rejects_mismatched_primary_tests() -> None:
    manifest = _manifest()
    manifest["minimum_annualized_difference"] = {
        "generated-minus-base-catalog": 0.005
    }
    with pytest.raises(ValueError, match="exactly match"):
        _validate_manifest(manifest)

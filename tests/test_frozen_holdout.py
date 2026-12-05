from __future__ import annotations

import pytest

from scripts.evaluate_frozen_family_holdout import _validate_manifest


def _manifest() -> dict[str, object]:
    return {
        "algorithm_commit": "abc123",
        "base_manifest": "base.json",
        "bootstrap": {},
        "families": [
            {"id": "one"},
            {"id": "two"},
        ],
        "frozen_paths": ["src/tacit_agent"],
        "minimum_annualized_difference": {
            "candidate-minus-market-beta": 0.005,
            "candidate-minus-strong-baseline": 0.005,
        },
        "output_dir": "output",
        "project": "holdout",
        "seeds": [7],
    }


def test_validate_manifest_accepts_preregistered_suite() -> None:
    _validate_manifest(_manifest())


def test_validate_manifest_rejects_duplicate_families() -> None:
    manifest = _manifest()
    manifest["families"] = [{"id": "same"}, {"id": "same"}]
    with pytest.raises(ValueError, match="unique"):
        _validate_manifest(manifest)


def test_validate_manifest_rejects_missing_primary_effect_threshold() -> None:
    manifest = _manifest()
    manifest["minimum_annualized_difference"] = {
        "candidate-minus-market-beta": 0.005
    }
    with pytest.raises(ValueError, match="exactly match"):
        _validate_manifest(manifest)

from __future__ import annotations

from scripts.evaluate_catalog_generation_family_suite import _load_manifest, _assembled_config


def test_family_suite_policy_override_is_deep_merged(tmp_path) -> None:
    manifest_path = tmp_path / "manifest.json"
    base_path = tmp_path / "base.json"
    base_path.write_text(
        '{"common": {"policies": [{"id": "p", "plugin": {"params": {"a": 1, "b": 2}}}], "actions": [], "data_provider": {"params": {}}, "reward_sampler": {}, "rule_extractor": {}, "backtester": {}}, "analysis": {"report_metrics": []}}',
        encoding="utf-8",
    )
    manifest_path.write_text(
        '{"base_config": "base.json", "policy_id": "p", "policy_override": {"plugin": {"params": {"b": 3}}}, "common_override": {}, "action_generator": {}, "project": "p", "output_dir": "o", "seeds": [7]}',
        encoding="utf-8",
    )
    manifest = _load_manifest(manifest_path)
    config = _assembled_config(
        manifest_path,
        manifest,
        {"id": "f", "portfolio_url": "u", "secondary_rank_feature": "x"},
    )
    assert config["common"]["policies"][0]["plugin"]["params"] == {"a": 1, "b": 3}

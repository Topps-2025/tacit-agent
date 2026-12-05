from __future__ import annotations

import json

from scripts.evaluate_catalog_generation_family_suite import _load_manifest


def test_family_suite_manifest_resolves_nested_extends(tmp_path) -> None:
    root = tmp_path / "configs"
    root.mkdir()
    (root / "base.json").write_text(
        json.dumps({"families": [{"id": "base"}], "common": {"a": 1}}),
        encoding="utf-8",
    )
    (root / "middle.json").write_text(
        json.dumps({"extends": "base.json", "common": {"b": 2}}),
        encoding="utf-8",
    )
    (root / "leaf.json").write_text(
        json.dumps({"extends": "middle.json", "common": {"a": 3}}),
        encoding="utf-8",
    )

    manifest = _load_manifest(root / "leaf.json")

    assert manifest["families"] == [{"id": "base"}]
    assert manifest["common"] == {"a": 3, "b": 2}

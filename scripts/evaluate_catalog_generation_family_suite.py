"""Evaluate one frozen action generator across consumed factor families."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scripts.evaluate_consumed_family_suite import _portfolio_metrics
    from scripts.evaluate_fair_baselines import _policy_returns
except ModuleNotFoundError:  # Direct execution places scripts/ on sys.path.
    from evaluate_consumed_family_suite import _portfolio_metrics
    from evaluate_fair_baselines import _policy_returns
from tacit_agent.config import deep_merge, load_json
from tacit_agent.statistics import circular_block_bootstrap_difference, holm_adjust
from tacit_agent.workflow import run_preexperiment


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs" / "french_catalog_generation_family_suite.json"


def _load_manifest(path: Path) -> dict[str, Any]:
    """Resolve composable manifests without duplicating family definitions."""

    manifest = load_json(path)
    extends = manifest.get("extends")
    if not extends:
        return manifest
    parent = _load_manifest(path.parent / str(extends))
    return deep_merge(
        parent,
        {key: value for key, value in manifest.items() if key != "extends"},
    )


def _replace_characteristic_features(
    config: dict[str, Any], primary_feature: str, secondary_feature: str
) -> None:
    for action in config["common"]["actions"]:
        operator_params = action["operator"].get("params", {})
        if "columns" in operator_params:
            operator_params["columns"] = [
                primary_feature if value == "size_rank" else
                secondary_feature if value == "bm_rank" else value
                for value in operator_params["columns"]
            ]
        model_params = action["model"].get("params", {})
        coefficients = model_params.get("coefficients")
        if coefficients:
            if "size_rank" in coefficients:
                coefficients[primary_feature] = coefficients.pop("size_rank")
            if "bm_rank" in coefficients:
                coefficients[secondary_feature] = coefficients.pop("bm_rank")


def _replace_secondary_feature(config: dict[str, Any], feature: str) -> None:
    _replace_characteristic_features(config, "size_rank", feature)


def _assembled_config(
    manifest_path: Path, manifest: dict[str, Any], family: dict[str, Any]
) -> dict[str, Any]:
    base = load_json(manifest_path.parent / str(manifest["base_config"]))
    policy_id = str(manifest["policy_id"])
    common = deepcopy(base["common"])
    common["policies"] = [
        item for item in common["policies"] if item["id"] == policy_id
    ]
    if len(common["policies"]) != 1:
        raise ValueError(f"unknown or duplicate policy id: {policy_id}")
    common["record_return_series"] = True
    if not bool(manifest.get("keep_descriptor_encoder", False)):
        common.pop("descriptor_encoder", None)
    common = deep_merge(common, manifest["common_override"])
    common["action_generator"] = deepcopy(manifest["action_generator"])
    policy_override = manifest.get("policy_override")
    if policy_override:
        common["policies"] = [
            deep_merge(policy, policy_override)
            for policy in common["policies"]
        ]
    provider = common["data_provider"]["params"]
    provider["portfolio_url"] = str(family["portfolio_url"])
    primary_feature = str(family.get("primary_rank_feature", "size_rank"))
    provider["primary_rank_feature"] = primary_feature
    provider["secondary_rank_feature"] = str(family["secondary_rank_feature"])
    scenario_id = str(family["id"])
    config = {
        "project": f"{manifest['project']}::{scenario_id}",
        "output_dir": str(Path(str(manifest["output_dir"])) / scenario_id),
        "seeds": deepcopy(manifest["seeds"]),
        "analysis": {
            "candidate": policy_id,
            "baseline": policy_id,
            "reference_contextual": "full_validation_contextual",
            "reference_global": "full_validation_global",
            "report_metrics": deepcopy(base["analysis"]["report_metrics"]),
        },
        "common": common,
        "scenarios": [
            {
                "id": scenario_id,
                "description": "Graph-generated directional catalog on a consumed family.",
            }
        ],
    }
    _replace_characteristic_features(
        config, primary_feature, str(family["secondary_rank_feature"])
    )
    return config


def _load_summary(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = _load_manifest(manifest_path)
    output_root = Path(str(manifest["output_dir"]))
    output_root.mkdir(parents=True, exist_ok=True)
    policy_id = str(manifest["policy_id"])

    family_results: dict[str, Any] = {}
    candidate_streams: list[np.ndarray] = []
    baseline_streams: list[np.ndarray] = []
    market_streams: list[np.ndarray] = []
    shared_dates: list[str] | None = None

    for family in manifest["families"]:
        family_id = str(family["id"])
        baseline_result = _load_summary(str(family["baseline_summary"]))
        baseline_dates, baseline_returns = _policy_returns(
            baseline_result,
            str(family["baseline_scenario"]),
            str(
                family.get(
                    "baseline_policy",
                    manifest.get("baseline_policy_id", policy_id),
                )
            ),
            "long_only_returns",
        )
        candidate_summary = (
            family.get("candidate_summary")
            if bool(manifest.get("reuse_candidate_summaries", True))
            else None
        )
        if candidate_summary:
            candidate_result = _load_summary(str(candidate_summary))
            candidate_scenario = str(family["candidate_scenario"])
        else:
            config = _assembled_config(manifest_path, manifest, family)
            family_output = output_root / family_id
            family_output.mkdir(parents=True, exist_ok=True)
            config_path = family_output / "assembled-config.json"
            config_path.write_text(
                json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            candidate_result = run_preexperiment(config_path)
            candidate_scenario = family_id
        candidate_dates, candidate_returns = _policy_returns(
            candidate_result,
            candidate_scenario,
            policy_id,
            "long_only_returns",
        )
        market_dates, market_returns = _policy_returns(
            candidate_result,
            candidate_scenario,
            policy_id,
            "benchmark_returns",
        )
        if baseline_dates != candidate_dates or candidate_dates != market_dates:
            raise ValueError(f"unaligned traces for family {family_id}")
        if shared_dates is None:
            shared_dates = candidate_dates
        elif candidate_dates != shared_dates:
            raise ValueError("family test dates are not aligned")
        candidate_streams.append(candidate_returns)
        baseline_streams.append(baseline_returns)
        market_streams.append(market_returns)
        family_results[family_id] = {
            "candidate": _portfolio_metrics(candidate_returns, 12),
            "baseline": _portfolio_metrics(baseline_returns, 12),
            "market": _portfolio_metrics(market_returns, 12),
        }

    candidate = np.mean(np.vstack(candidate_streams), axis=0)
    baseline = np.mean(np.vstack(baseline_streams), axis=0)
    market_matrix = np.vstack(market_streams)
    if not np.allclose(market_matrix, market_matrix[0], atol=1e-12):
        raise ValueError("families do not share the same market benchmark")
    market = market_matrix[0]
    bootstrap = manifest["bootstrap"]
    comparisons = {
        "generated-minus-base-catalog": circular_block_bootstrap_difference(
            candidate,
            baseline,
            annualization=int(bootstrap["annualization"]),
            block_length=int(bootstrap["block_length"]),
            samples=int(bootstrap["samples"]),
            seed=int(bootstrap["seed"]),
            confidence_level=float(bootstrap["confidence_level"]),
        ),
        "generated-minus-market-beta": circular_block_bootstrap_difference(
            candidate,
            market,
            annualization=int(bootstrap["annualization"]),
            block_length=int(bootstrap["block_length"]),
            samples=int(bootstrap["samples"]),
            seed=int(bootstrap["seed"]),
            confidence_level=float(bootstrap["confidence_level"]),
        ),
    }
    adjusted = holm_adjust(
        {name: value["one_sided_p_value"] for name, value in comparisons.items()}
    )
    alpha = float(bootstrap["family_wise_alpha"])
    for name, value in comparisons.items():
        value["holm_adjusted_p_value"] = adjusted[name]
        value["passes_gate"] = bool(
            value["annualized_mean_difference"] > 0
            and value["annualized_mean_ci"][0] > 0
            and adjusted[name] < alpha
        )
    evidence = {
        "status": "consumed-development-catalog-generation-family-suite",
        "family_selection": "all seven consumed families, equal weight",
        "policy_id": policy_id,
        "families": family_results,
        "composite": {
            "candidate": _portfolio_metrics(candidate, 12),
            "baseline": _portfolio_metrics(baseline, 12),
            "market": _portfolio_metrics(market, 12),
        },
        "comparisons": comparisons,
        "gate_passed": all(value["passes_gate"] for value in comparisons.values()),
        "bootstrap_contract": bootstrap,
        "dates": shared_dates,
    }
    evidence_path = output_root / "catalog-generation-family-suite-evidence.json"
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(evidence, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

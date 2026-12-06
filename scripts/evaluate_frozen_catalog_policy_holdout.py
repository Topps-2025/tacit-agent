"""Evaluate a frozen catalog-policy router on unseen factor-coordinate families."""

from __future__ import annotations

import argparse
import json
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scripts.evaluate_catalog_generation_family_suite import (
        _replace_characteristic_features,
    )
    from scripts.evaluate_fair_baselines import _policy_returns
except ModuleNotFoundError:  # Direct execution places scripts/ on sys.path.
    from evaluate_catalog_generation_family_suite import _replace_characteristic_features
    from evaluate_fair_baselines import _policy_returns
from tacit_agent.config import deep_merge, load_json
from tacit_agent.statistics import circular_block_bootstrap_difference, holm_adjust
from tacit_agent.workflow import run_preexperiment


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs" / "french_catalog_policy_holdout_suite.json"


def _portfolio_metrics(returns: np.ndarray, annualization: int) -> dict[str, float]:
    volatility = float(returns.std(ddof=1)) if returns.size > 1 else 0.0
    return {
        "observations": int(returns.size),
        "cumulative_return": float(np.prod(1.0 + returns) - 1.0),
        "annualized_return": float(returns.mean() * annualization),
        "annualized_volatility": float(volatility * np.sqrt(annualization)),
        "sharpe": (
            float(returns.mean() / volatility * np.sqrt(annualization))
            if volatility > 0
            else 0.0
        ),
    }


def _validate_manifest(manifest: dict[str, Any]) -> None:
    required = {
        "action_generator",
        "algorithm_commit",
        "base_config",
        "bootstrap",
        "common_override",
        "failure_rule",
        "families",
        "family_selection_rule",
        "frozen_paths",
        "minimum_annualized_difference",
        "output_dir",
        "policy_id",
        "baseline_policy_id",
        "primary_endpoint",
        "project",
        "seeds",
    }
    missing = sorted(required - set(manifest))
    if missing:
        raise ValueError(f"holdout manifest is missing fields: {', '.join(missing)}")
    families = manifest["families"]
    if len(families) < 2:
        raise ValueError("a policy holdout needs at least two preregistered families")
    ids = [str(item.get("id", "")) for item in families]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("holdout family ids must be non-empty and unique")
    for family in families:
        for field in ("portfolio_url", "primary_rank_feature", "secondary_rank_feature"):
            if not family.get(field):
                raise ValueError(f"holdout family {family['id']} is missing {field}")
    if len(manifest["seeds"]) != 1:
        raise ValueError("the frozen deterministic policy requires exactly one seed")
    if manifest["policy_id"] == manifest["baseline_policy_id"]:
        raise ValueError("candidate and baseline policy ids must differ")
    expected = {"candidate-minus-baseline-policy", "candidate-minus-market-beta"}
    if set(manifest["minimum_annualized_difference"]) != expected:
        raise ValueError("minimum-effect keys must exactly match the primary tests")


def _assert_frozen_core(manifest: dict[str, Any]) -> None:
    command = [
        "git",
        "diff",
        "--quiet",
        str(manifest["algorithm_commit"]),
        "--",
        *[str(value) for value in manifest["frozen_paths"]],
    ]
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            "frozen algorithm paths differ from the preregistered algorithm commit"
        )


def _family_config(
    manifest_path: Path, manifest: dict[str, Any], family: dict[str, Any]
) -> dict[str, Any]:
    base = load_json(manifest_path.parent / str(manifest["base_config"]))
    common = deepcopy(base["common"])
    policy_ids = {str(manifest["policy_id"]), str(manifest["baseline_policy_id"])}
    common["policies"] = [
        item for item in common["policies"] if str(item["id"]) in policy_ids
    ]
    if {str(item["id"]) for item in common["policies"]} != policy_ids:
        raise ValueError("holdout policy ids are not both present in base config")
    candidate_override = manifest.get("candidate_policy_override")
    if candidate_override:
        common["policies"] = [
            deep_merge(policy, candidate_override)
            if str(policy["id"]) == str(manifest["policy_id"])
            else policy
            for policy in common["policies"]
        ]
    common["record_return_series"] = True
    common = deep_merge(common, manifest["common_override"])
    common["action_generator"] = deepcopy(manifest["action_generator"])
    provider = common["data_provider"]["params"]
    provider["portfolio_url"] = str(family["portfolio_url"])
    provider["primary_rank_feature"] = str(family["primary_rank_feature"])
    provider["secondary_rank_feature"] = str(family["secondary_rank_feature"])
    config = {
        "project": f"{manifest['project']}::{family['id']}",
        "output_dir": str(Path(str(manifest["output_dir"])) / str(family["id"])),
        "seeds": deepcopy(manifest["seeds"]),
        "analysis": {
            "candidate": str(manifest["policy_id"]),
            "baseline": str(manifest["baseline_policy_id"]),
            "reference_contextual": "full_validation_contextual",
            "reference_global": "full_validation_global",
            "report_metrics": deepcopy(base["analysis"]["report_metrics"]),
        },
        "common": common,
        "scenarios": [
            {
                "id": str(family["id"]),
                "description": "Unseen primary-secondary French portfolio coordinate family.",
            }
        ],
    }
    _replace_characteristic_features(
        config,
        str(family["primary_rank_feature"]),
        str(family["secondary_rank_feature"]),
    )
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = load_json(manifest_path)
    _validate_manifest(manifest)
    _assert_frozen_core(manifest)

    output_root = Path(str(manifest["output_dir"]))
    evidence_path = output_root / "frozen-catalog-policy-holdout-evidence.json"
    if evidence_path.exists():
        raise FileExistsError(f"immutable holdout evidence already exists: {evidence_path}")
    output_root.mkdir(parents=True, exist_ok=True)
    preregistration_path = output_root / "preregistration.json"
    if not preregistration_path.exists():
        preregistration_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    candidate_id = str(manifest["policy_id"])
    baseline_id = str(manifest["baseline_policy_id"])
    candidate_streams: list[np.ndarray] = []
    baseline_streams: list[np.ndarray] = []
    market_streams: list[np.ndarray] = []
    family_results: dict[str, Any] = {}
    shared_dates: list[str] | None = None

    for family in manifest["families"]:
        family_id = str(family["id"])
        config = _family_config(manifest_path, manifest, family)
        family_output = output_root / family_id
        family_output.mkdir(parents=True, exist_ok=True)
        config_path = family_output / "assembled-config.json"
        config_path.write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        result = run_preexperiment(config_path)
        dates, candidate_returns = _policy_returns(
            result, family_id, candidate_id, "long_only_returns"
        )
        baseline_dates, baseline_returns = _policy_returns(
            result, family_id, baseline_id, "long_only_returns"
        )
        market_dates, market_returns = _policy_returns(
            result, family_id, candidate_id, "benchmark_returns"
        )
        if dates != baseline_dates or dates != market_dates:
            raise ValueError(f"unaligned policy traces inside family {family_id}")
        if shared_dates is None:
            shared_dates = dates
        elif dates != shared_dates:
            raise ValueError("preregistered family test dates are not aligned")
        candidate_streams.append(candidate_returns)
        baseline_streams.append(baseline_returns)
        market_streams.append(market_returns)
        candidate_audit = [
            run["policies"][candidate_id]["deployment"].get("policy_audit")
            for run in result["scenarios"][family_id]["runs"]
        ]
        family_results[family_id] = {
            "source": {
                "portfolio_url": str(family["portfolio_url"]),
                "primary_rank_feature": str(family["primary_rank_feature"]),
                "secondary_rank_feature": str(family["secondary_rank_feature"]),
            },
            "candidate": _portfolio_metrics(candidate_returns, 12),
            "baseline": _portfolio_metrics(baseline_returns, 12),
            "market": _portfolio_metrics(market_returns, 12),
            "candidate_policy_audit": candidate_audit,
            "source_hash": result["source_hash"],
            "config_hash": result["config_hash"],
        }

    candidate = np.mean(np.vstack(candidate_streams), axis=0)
    baseline = np.mean(np.vstack(baseline_streams), axis=0)
    market_matrix = np.vstack(market_streams)
    if not np.allclose(market_matrix, market_matrix[0], atol=1e-12):
        raise ValueError("holdout families do not share the same market benchmark")
    market = market_matrix[0]
    bootstrap = manifest["bootstrap"]
    comparisons = {
        "candidate-minus-baseline-policy": circular_block_bootstrap_difference(
            candidate,
            baseline,
            annualization=int(bootstrap["annualization"]),
            block_length=int(bootstrap["block_length"]),
            samples=int(bootstrap["samples"]),
            seed=int(bootstrap["seed"]),
            confidence_level=float(bootstrap["confidence_level"]),
        ),
        "candidate-minus-market-beta": circular_block_bootstrap_difference(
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
        {name: payload["one_sided_p_value"] for name, payload in comparisons.items()}
    )
    alpha = float(bootstrap["family_wise_alpha"])
    minimums = manifest["minimum_annualized_difference"]
    for name, payload in comparisons.items():
        payload["minimum_annualized_difference"] = float(minimums[name])
        payload["holm_adjusted_p_value"] = adjusted[name]
        payload["passes_gate"] = bool(
            payload["annualized_mean_difference"] >= float(minimums[name])
            and payload["annualized_mean_ci"][0] > 0.0
            and adjusted[name] < alpha
        )
    gate_passed = all(payload["passes_gate"] for payload in comparisons.values())
    evidence = {
        "status": "frozen-independent-catalog-policy-holdout-suite",
        "verdict": "PASS" if gate_passed else "FAIL",
        "algorithm_commit": str(manifest["algorithm_commit"]),
        "candidate_policy": candidate_id,
        "baseline_policy": baseline_id,
        "intervention": "policy_router_only_on_shared_generated_catalog",
        "same_action_catalog": True,
        "same_temporal_split": True,
        "same_research_budget": True,
        "same_feedback_contract": True,
        "hyperparameters_changed_after_holdout": False,
        "family_selection": str(manifest["family_selection_rule"]),
        "primary_endpoint": str(manifest["primary_endpoint"]),
        "failure_rule": str(manifest["failure_rule"]),
        "dates": shared_dates,
        "families": family_results,
        "composite": {
            "candidate": _portfolio_metrics(candidate, 12),
            "baseline": _portfolio_metrics(baseline, 12),
            "market": _portfolio_metrics(market, 12),
        },
        "comparisons": comparisons,
        "gate_passed": gate_passed,
        "bootstrap_contract": bootstrap,
    }
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(evidence, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

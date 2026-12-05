"""Compare one policy on a base catalog versus a graph-generated catalog."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

try:
    from scripts.evaluate_fair_baselines import _policy_returns
except ModuleNotFoundError:  # Direct execution places scripts/ on sys.path.
    from evaluate_fair_baselines import _policy_returns
from tacit_agent.config import deep_merge, load_json
from tacit_agent.statistics import circular_block_bootstrap_difference, holm_adjust
from tacit_agent.workflow import run_preexperiment


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs" / "french_catalog_generation_probe.json"


def _assemble(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    base = load_json(manifest_path.parent / str(manifest["base_config"]))
    policy_id = str(manifest["policy_id"])
    policies = [
        item for item in base["common"]["policies"] if item["id"] == policy_id
    ]
    if len(policies) != 1:
        raise ValueError(f"unknown or duplicate policy id: {policy_id}")
    common = deepcopy(base["common"])
    common["policies"] = policies
    common["record_return_series"] = True
    common.pop("descriptor_encoder", None)
    common = deep_merge(common, manifest["common_override"])
    base_scenario = str(manifest["base_scenario"])
    generated_scenario = str(manifest["generated_scenario"])
    return {
        "project": str(manifest["project"]),
        "output_dir": str(manifest["output_dir"]),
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
                "id": base_scenario,
                "description": "Initial action catalog without graph generation.",
            },
            {
                "id": generated_scenario,
                "description": "Same policy and budget with graph-generated atomic actions.",
                "override": {"action_generator": deepcopy(manifest["action_generator"])},
            },
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = load_json(manifest_path)
    config = _assemble(manifest_path, manifest)
    output_dir = Path(str(manifest["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "assembled-config.json"
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    result = run_preexperiment(config_path)

    policy_id = str(manifest["policy_id"])
    base_scenario = str(manifest["base_scenario"])
    generated_scenario = str(manifest["generated_scenario"])
    base_dates, base_returns = _policy_returns(
        result, base_scenario, policy_id, "long_only_returns"
    )
    generated_dates, generated_returns = _policy_returns(
        result, generated_scenario, policy_id, "long_only_returns"
    )
    market_dates, market_returns = _policy_returns(
        result, generated_scenario, policy_id, "benchmark_returns"
    )
    if base_dates != generated_dates or generated_dates != market_dates:
        raise ValueError("catalog comparison return traces are not date-aligned")

    bootstrap = manifest["bootstrap"]
    comparisons = {
        "generated-minus-base-catalog": circular_block_bootstrap_difference(
            generated_returns,
            base_returns,
            annualization=int(bootstrap["annualization"]),
            block_length=int(bootstrap["block_length"]),
            samples=int(bootstrap["samples"]),
            seed=int(bootstrap["seed"]),
            confidence_level=float(bootstrap["confidence_level"]),
        ),
        "generated-minus-market-beta": circular_block_bootstrap_difference(
            generated_returns,
            market_returns,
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
    for name, payload in comparisons.items():
        payload["holm_adjusted_p_value"] = adjusted[name]
        payload["passes_gate"] = bool(
            payload["annualized_mean_difference"] > 0
            and payload["annualized_mean_ci"][0] > 0
            and adjusted[name] < alpha
        )
    runs = result["scenarios"][generated_scenario]["runs"]
    generated_ids = [
        run["action_generation"]["generated_action_ids"] for run in runs
    ]
    evidence = {
        "status": "consumed-development-catalog-generation",
        "policy_id": policy_id,
        "same_policy": True,
        "same_temporal_split": True,
        "same_research_budget": True,
        "same_feedback_contract": True,
        "intervention": "action_generator_only",
        "base_scenario": base_scenario,
        "generated_scenario": generated_scenario,
        "generated_action_ids": generated_ids,
        "comparisons": comparisons,
        "gate_passed": all(value["passes_gate"] for value in comparisons.values()),
        "metrics": {
            scenario_id: {
                metric: float(
                    result["scenarios"][scenario_id]["aggregate"][policy_id][
                        "metrics"
                    ][metric]["mean"]
                )
                for metric in (
                    "long_only_cumulative_return",
                    "benchmark_cumulative_return",
                    "annualized_alpha",
                    "information_ratio",
                )
            }
            for scenario_id in (base_scenario, generated_scenario)
        },
        "bootstrap_contract": bootstrap,
        "source_hash": result["source_hash"],
        "config_hash": result["config_hash"],
    }
    evidence_path = output_dir / "catalog-generation-evidence.json"
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(evidence, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Run and summarize the fixed-versus-discovered expert-catalog benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from tacit_agent.config import load_json
from tacit_agent.workflow import run_preexperiment


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "expert_discovery_preexperiment.json"


def _metric(result: dict, scenario_id: str, policy_id: str, metric: str) -> float:
    return float(
        result["scenarios"][scenario_id]["aggregate"][policy_id]["metrics"][metric][
            "mean"
        ]
    )


def main() -> None:
    output = Path(load_json(CONFIG)["output_dir"]) / "catalog-comparison.json"
    result = run_preexperiment(CONFIG)
    scenario_ids = (
        "fixed-catalog",
        "flat-budgeted-discovery",
        "evidence-guided-discovery",
    )
    metrics = ["rank_ic_mean", "sharpe", "cumulative_return"]
    policies = {
        "learned_policy": str(result["analysis"]["candidate"]),
        "validation_oracle": str(result["analysis"]["reference_contextual"]),
    }
    comparison = {
        label: {
            metric: {
                scenario_id: _metric(result, scenario_id, policy_id, metric)
                for scenario_id in scenario_ids
            }
            for metric in metrics
        }
        for label, policy_id in policies.items()
    }
    for policy_metrics in comparison.values():
        for values in policy_metrics.values():
            values["guided_minus_flat"] = (
                values["evidence-guided-discovery"]
                - values["flat-budgeted-discovery"]
            )
            values["guided_minus_fixed"] = (
                values["evidence-guided-discovery"] - values["fixed-catalog"]
            )
    retained_by_scenario = {
        scenario_id: {
            str(run["seed"]): run["expert_discovery"]["retained_action_ids"]
            for run in result["scenarios"][scenario_id]["runs"]
        }
        for scenario_id in scenario_ids[1:]
    }
    payload = {
        "controlled_difference": (
            "Flat and evidence-guided discovery use the same grammar, three-candidate "
            "proposal budget, OOS retention rule, models, splits, and policy budget."
        ),
        "comparison_policies": policies,
        "metrics": comparison,
        "retained_action_ids_by_scenario_and_seed": retained_by_scenario,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

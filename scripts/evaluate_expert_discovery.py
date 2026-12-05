"""Run and summarize the fixed-versus-discovered expert-catalog benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from tacit_agent.workflow import run_preexperiment


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "expert_discovery_preexperiment.json"
OUTPUT = ROOT / "experiments" / "expert-discovery" / "catalog-comparison.json"


def _metric(result: dict, scenario_id: str, policy_id: str, metric: str) -> float:
    return float(
        result["scenarios"][scenario_id]["aggregate"][policy_id]["metrics"][metric][
            "mean"
        ]
    )


def main() -> None:
    result = run_preexperiment(CONFIG)
    fixed_id = "fixed-catalog"
    discovery_id = "training-only-discovery"
    metrics = ["rank_ic_mean", "sharpe", "cumulative_return"]
    policies = {
        "learned_policy": str(result["analysis"]["candidate"]),
        "validation_oracle": str(result["analysis"]["reference_contextual"]),
    }
    comparison = {
        label: {
            metric: {
                "fixed_catalog": _metric(result, fixed_id, policy_id, metric),
                "training_only_discovery": _metric(
                    result, discovery_id, policy_id, metric
                ),
            }
            for metric in metrics
        }
        for label, policy_id in policies.items()
    }
    for policy_metrics in comparison.values():
        for values in policy_metrics.values():
            values["difference"] = (
                values["training_only_discovery"] - values["fixed_catalog"]
            )
    discovery_runs = result["scenarios"][discovery_id]["runs"]
    retained_by_seed = {
        str(run["seed"]): run["expert_discovery"]["retained_action_ids"]
        for run in discovery_runs
    }
    payload = {
        "controlled_difference": (
            "Only the training-only expert-discovery layer differs between scenarios."
        ),
        "comparison_policies": policies,
        "metrics": comparison,
        "retained_action_ids_by_seed": retained_by_seed,
    }
    OUTPUT.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

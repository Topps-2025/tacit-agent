"""Run the standalone-versus-residual-augmentation mechanism benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from tacit_agent.config import load_json
from tacit_agent.workflow import run_preexperiment


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "residual_augmentation_preexperiment.json"


def main() -> None:
    output = Path(load_json(CONFIG)["output_dir"]) / "comparison.json"
    result = run_preexperiment(CONFIG)
    policy = str(result["analysis"]["candidate"])
    scenario_ids = ("fixed-parent", "standalone-mutations", "residual-augmentations")
    metrics = ("rank_ic_mean", "sharpe", "cumulative_return")
    payload = {
        "controlled_difference": (
            "Standalone and residual discovery use the same mutation grammar, "
            "three-candidate proposal budget, retention test, and learner."
        ),
        "policy": policy,
        "metrics": {
            metric: {
                scenario_id: float(
                    result["scenarios"][scenario_id]["aggregate"][policy]["metrics"][
                        metric
                    ]["mean"]
                )
                for scenario_id in scenario_ids
            }
            for metric in metrics
        },
        "retained_by_scenario_and_seed": {
            scenario_id: {
                str(run["seed"]): (
                    run["expert_discovery"]["retained_action_ids"]
                    if run["expert_discovery"] is not None
                    else []
                )
                for run in result["scenarios"][scenario_id]["runs"]
            }
            for scenario_id in scenario_ids
        },
    }
    for values in payload["metrics"].values():
        values["residual_minus_standalone"] = (
            values["residual-augmentations"] - values["standalone-mutations"]
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

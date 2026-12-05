"""Paired multi-seed robustness check for the online baseline and candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tacit_agent.config import load_json
from tacit_agent.workflow import (
    _evaluate_online_policy,
    _fit_policy,
    _precompute_online_rewards,
    _prepare_scenario,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_json(args.config)
    common = config["common"]
    scenario = config["scenarios"][0]
    prepared = _prepare_scenario(scenario, common, int(common["evaluation_seed"]))
    online_rewards = _precompute_online_rewards(
        prepared["context_ids"],
        prepared["action_ids"],
        prepared["panel"],
        prepared["split"].test,
        prepared["evaluations"],
        common.get("selection_reward"),
    )
    selected_ids = {
        str(config["analysis"]["candidate"]),
        str(config["analysis"]["baseline"]),
    }
    policy_specs = {
        str(item["id"]): item["plugin"]
        for item in common["policies"]
        if str(item["id"]) in selected_ids
    }
    records: list[dict[str, object]] = []
    for seed in config["seeds"]:
        policy_metrics: dict[str, dict[str, float]] = {}
        for policy_id, policy_spec in policy_specs.items():
            _, policy = _fit_policy(
                policy_id,
                policy_spec,
                prepared["context_ids"],
                prepared["action_ids"],
                prepared["evaluations"],
                prepared["descriptors"],
                common["reward_sampler"],
                int(common["research_budget"]),
                int(seed),
                str(common.get("validation_feedback_mode", "selected")),
            )
            metrics, _ = _evaluate_online_policy(
                policy,
                prepared["context_ids"],
                prepared["action_ids"],
                prepared["panel"],
                prepared["split"].test,
                prepared["evaluations"],
                prepared["backtester"],
                common.get("selection_reward"),
                int(common["label_delay_periods"]),
                str(common["online_feedback_mode"]),
                online_rewards,
            )
            policy_metrics[policy_id] = metrics
        records.append({"seed": int(seed), "policies": policy_metrics})

    metric_names = (
        "long_only_cumulative_return",
        "information_ratio",
        "annualized_alpha",
        "rank_ic_mean",
    )
    aggregate: dict[str, object] = {}
    for policy_id in policy_specs:
        aggregate[policy_id] = {}
        for metric_name in metric_names:
            values = np.asarray(
                [record["policies"][policy_id][metric_name] for record in records],
                dtype=float,
            )
            aggregate[policy_id][metric_name] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "ci95_half_width": float(
                    1.96 * values.std(ddof=1) / np.sqrt(len(values))
                ),
                "values": values.tolist(),
            }
    candidate = str(config["analysis"]["candidate"])
    baseline = str(config["analysis"]["baseline"])
    paired: dict[str, object] = {}
    for metric_name in metric_names:
        differences = np.asarray(
            [
                record["policies"][candidate][metric_name]
                - record["policies"][baseline][metric_name]
                for record in records
            ],
            dtype=float,
        )
        paired[metric_name] = {
            "mean": float(differences.mean()),
            "ci95_half_width": float(
                1.96 * differences.std(ddof=1) / np.sqrt(len(differences))
            ),
            "win_rate": float(np.mean(differences > 0)),
            "values": differences.tolist(),
        }
    result = {
        "candidate": candidate,
        "baseline": baseline,
        "market_cumulative_return": float(
            records[0]["policies"][candidate]["benchmark_cumulative_return"]
        ),
        "aggregate": aggregate,
        "paired": paired,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    compact = {
        key: result[key]
        for key in (
            "candidate",
            "baseline",
            "market_cumulative_return",
            "aggregate",
            "paired",
        )
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

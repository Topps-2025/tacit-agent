"""Freeze-tested evaluation on an untouched French 25 sort family."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from tacit_agent.config import load_json
from tacit_agent.workflow import (
    _evaluate_online_policy,
    _fit_policy,
    _precompute_online_rewards,
    _prepare_scenario,
)


DEFAULT_HOLDOUT_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "25_Portfolios_ME_OP_5x5_CSV.zip"
)


def _holdout_config(
    config: dict[str, object],
    portfolio_url: str = DEFAULT_HOLDOUT_URL,
    secondary_rank_feature: str = "profitability_rank",
) -> dict[str, object]:
    frozen = deepcopy(config)
    common = frozen["common"]
    provider = common["data_provider"]["params"]
    provider["portfolio_url"] = portfolio_url
    provider["secondary_rank_feature"] = secondary_rank_feature
    for action in common["actions"]:
        params = action["operator"].get("params", {})
        if "columns" in params:
            params["columns"] = [
                secondary_rank_feature if value == "bm_rank" else value
                for value in params["columns"]
            ]
        model_params = action["model"].get("params", {})
        if "coefficients" in model_params and "bm_rank" in model_params["coefficients"]:
            coefficients = model_params["coefficients"]
            coefficients[secondary_rank_feature] = coefficients.pop("bm_rank")
    return frozen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--portfolio-url", default=DEFAULT_HOLDOUT_URL)
    parser.add_argument("--secondary-rank-feature", default="profitability_rank")
    parser.add_argument("--expert-discovery-config", type=Path)
    parser.add_argument("--algorithm-commit", required=True)
    args = parser.parse_args()
    config = _holdout_config(
        load_json(args.config), args.portfolio_url, args.secondary_rank_feature
    )
    common = config["common"]
    if args.expert_discovery_config is not None:
        discovery_config = load_json(args.expert_discovery_config)
        common["expert_discovery"] = discovery_config.get(
            "expert_discovery", discovery_config
        )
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
    results: dict[str, dict[str, float]] = {}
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
            0,
            str(common.get("validation_feedback_mode", "selected")),
        )
        metrics, deployment = _evaluate_online_policy(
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
        results[policy_id] = {**metrics, "decision_count": deployment["decision_count"]}
    candidate = str(config["analysis"]["candidate"])
    baseline = str(config["analysis"]["baseline"])
    result = {
        "status": "frozen_independent_holdout",
        "algorithm_commit": args.algorithm_commit,
        "portfolio_url": args.portfolio_url,
        "secondary_rank_feature": args.secondary_rank_feature,
        "hyperparameters_changed_after_holdout": False,
        "dates": {
            "train": int(prepared["split"].train["date"].nunique()),
            "validation": int(prepared["split"].validation["date"].nunique()),
            "test": int(prepared["split"].test["date"].nunique()),
        },
        "expert_discovery": prepared["expert_discovery"],
        "policies": results,
        "candidate_minus_baseline": {
            metric: float(results[candidate][metric] - results[baseline][metric])
            for metric in (
                "long_only_cumulative_return",
                "information_ratio",
                "annualized_alpha",
                "rank_ic_mean",
            )
        },
        "candidate_minus_market": float(
            results[candidate]["long_only_cumulative_return"]
            - results[candidate]["benchmark_cumulative_return"]
        ),
        "baseline_minus_market": float(
            results[baseline]["long_only_cumulative_return"]
            - results[baseline]["benchmark_cumulative_return"]
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run a small, reproducible development sweep over online policy parameters."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from tacit_agent.config import load_json
from tacit_agent.workflow import (
    _evaluate_online_policy,
    _fit_policy,
    _precompute_online_rewards,
    _prepare_scenario,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--policy", choices=("baseline", "graph"), default="baseline"
    )
    parser.add_argument(
        "--graph-grid", choices=("prior", "weights"), default="prior"
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_json(args.config)
    scenario = config["scenarios"][0]
    prepared = _prepare_scenario(scenario, config["common"], 0)
    common = config["common"]
    online_rewards = _precompute_online_rewards(
        prepared["context_ids"],
        prepared["action_ids"],
        prepared["panel"],
        prepared["split"].test,
        prepared["evaluations"],
        common.get("selection_reward"),
    )
    rows: list[dict[str, float | int]] = []
    if args.policy == "baseline":
        parameter_grid = [
            (discount, temperature, 0.0, 0.0, 1.0, 1.0)
            for discount, temperature in itertools.product(
                [0.0, 0.5, 0.8, 0.9, 0.94, 0.97, 0.99],
                [0.002, 0.005, 0.01, 0.02, 0.05],
            )
        ]
    else:
        if args.graph_grid == "prior":
            parameter_grid = [
                (0.9, 0.005, prior_weight, transfer_weight, 1.0, 1.0)
                for prior_weight, transfer_weight in itertools.product(
                    [0.0, 0.02, 0.05, 0.1, 0.25],
                    [0.0, 0.02, 0.05, 0.1, 0.25, 0.5],
                )
            ]
        else:
            parameter_grid = [
                (0.9, 0.005, 0.25, 0.0, direct_weight, abstraction_weight)
                for direct_weight, abstraction_weight in itertools.product(
                    [0.0, 0.25, 0.5, 1.0, 2.0],
                    [0.0, 0.25, 0.5, 1.0, 2.0],
                )
                if direct_weight + abstraction_weight > 0
            ]
    for (
        discount,
        temperature,
        prior_weight,
        transfer_weight,
        direct_weight,
        abstraction_weight,
    ) in parameter_grid:
        entrypoint = (
            "tacit_agent.policies:DiscountedContextualHedgePolicy"
            if args.policy == "baseline"
            else "tacit_agent.policies:GraphTacitAdaptiveHedgePolicy"
        )
        params = {
            "discount": discount,
            "ensemble_size": 9,
            "ensemble_temperature": temperature,
            "seed": "${seed}",
        }
        if args.policy == "graph":
            params.update(
                {
                    "prior_weight": prior_weight,
                    "transfer_weight": transfer_weight,
                    "direct_weight": direct_weight,
                    "abstraction_weight": abstraction_weight,
                }
            )
        policy_spec = {
            "entrypoint": entrypoint,
            "params": params,
        }
        _, policy = _fit_policy(
            "discounted_contextual_hedge",
            policy_spec,
            prepared["context_ids"],
            prepared["action_ids"],
            prepared["evaluations"],
            prepared["descriptors"],
            common["reward_sampler"],
            int(common["research_budget"]),
            args.seed,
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
            "full_information",
            online_rewards,
        )
        rows.append(
            {
                "discount": discount,
                "temperature": temperature,
                "prior_weight": prior_weight,
                "transfer_weight": transfer_weight,
                "direct_weight": direct_weight,
                "abstraction_weight": abstraction_weight,
                "long_only_cumulative_return": metrics[
                    "long_only_cumulative_return"
                ],
                "rank_ic_mean": metrics["rank_ic_mean"],
                "information_ratio": metrics["information_ratio"],
            }
        )
    rows.sort(key=lambda item: item["long_only_cumulative_return"], reverse=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows[:10], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

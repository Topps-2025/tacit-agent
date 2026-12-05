"""Measure whether the configured action catalog can reach the target benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_independent_holdout import _holdout_config
from tacit_agent.config import load_json
from tacit_agent.workflow import _evaluate_selection, _prepare_scenario


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = _holdout_config(load_json(args.config))
    common = config["common"]
    scenario = config["scenarios"][0]
    prepared = _prepare_scenario(scenario, common, int(common["evaluation_seed"]))
    rows = []
    for action_id in prepared["action_ids"]:
        selections = {
            context_id: action_id for context_id in prepared["context_ids"]
        }
        metrics = _evaluate_selection(
            selections,
            prepared["panel"],
            prepared["split"].test,
            prepared["evaluations"],
            prepared["backtester"],
        )
        rows.append({"action_id": action_id, **metrics})
    rows.sort(key=lambda item: item["long_only_cumulative_return"], reverse=True)
    result = {
        "best_action": rows[0],
        "market_cumulative_return": rows[0]["benchmark_cumulative_return"],
        "catalog_reaches_market": (
            rows[0]["long_only_cumulative_return"]
            > rows[0]["benchmark_cumulative_return"]
        ),
        "actions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

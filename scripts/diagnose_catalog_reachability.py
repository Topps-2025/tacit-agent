"""Diagnose action-catalog reachability without treating test oracles as evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tacit_agent.config import load_json
from tacit_agent.workflow import _evaluate_selection, _prepare_scenario


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = load_json(args.config)
    common = config["common"]
    scenario = config["scenarios"][0]
    prepared = _prepare_scenario(
        scenario, common, int(common.get("evaluation_seed", 0))
    )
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
        "status": "test-reachability-diagnostic-not-selection-evidence",
        "config": str(args.config.resolve()),
        "test_dates": int(
            prepared["split"].test[prepared["panel"].date_column].nunique()
        ),
        "expert_discovery": prepared["expert_discovery"],
        "best_single_action": rows[0],
        "market_cumulative_return": rows[0]["benchmark_cumulative_return"],
        "actions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

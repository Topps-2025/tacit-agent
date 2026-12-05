"""Command-line entry points for reproducible workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from tacit_agent.config import load_json
from tacit_agent.llm import StructuredActionProposer
from tacit_agent.plugins import instantiate
from tacit_agent.workflow import run_preexperiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tacit-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)
    preexperiment = subparsers.add_parser(
        "preexperiment", help="run a configured fair-comparison pre-experiment"
    )
    preexperiment.add_argument("--config", required=True, type=Path)
    llm_smoke = subparsers.add_parser(
        "llm-smoke", help="validate a configured LLM with a schema-constrained request"
    )
    llm_smoke.add_argument("--config", required=True, type=Path)
    llm_smoke.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "preexperiment":
        result = run_preexperiment(args.config)
        compact = {
            scenario_id: {
                policy_id: {
                    metric["key"]: payload["metrics"][metric["key"]]["mean"]
                    for metric in result["analysis"]["report_metrics"]
                }
                for policy_id, payload in scenario["aggregate"].items()
            }
            for scenario_id, scenario in result["scenarios"].items()
        }
        print(json.dumps(compact, indent=2))
        return 0
    if args.command == "llm-smoke":
        config = load_json(args.config)
        client = instantiate(config["client"])
        proposer = StructuredActionProposer(client)
        request = config["smoke_request"]
        result = proposer.propose(
            context=request["context"],
            actions=request["actions"],
            evidence=request.get("evidence", []),
            limit=int(request.get("limit", 3)),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps({"status": "ok", "model": result["model"]}, indent=2))
        return 0
    raise RuntimeError(f"unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

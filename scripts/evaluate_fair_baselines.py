"""Run the predeclared real-data development baseline and significance suite."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from tacit_agent.config import load_json
from tacit_agent.statistics import circular_block_bootstrap_difference, holm_adjust
from tacit_agent.workflow import run_preexperiment


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs" / "french_development_baselines.json"


def _policy_returns(
    result: dict[str, Any], scenario_id: str, policy_id: str, series: str
) -> tuple[list[str], np.ndarray]:
    runs = result["scenarios"][scenario_id]["runs"]
    traces = [
        run["policies"][policy_id]["deployment"]["backtest_trace"]
        for run in runs
    ]
    dates = [str(value) for value in traces[0]["dates"]]
    for trace in traces[1:]:
        if [str(value) for value in trace["dates"]] != dates:
            raise ValueError("policy return traces are not date-aligned")
    matrix = np.asarray([trace[series] for trace in traces], dtype=float)
    return dates, matrix.mean(axis=0)


def _assemble_config(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    config_dir = manifest_path.parent
    base = load_json(config_dir / str(manifest["base_config"]))
    selected_policy_ids = {str(value) for value in manifest["policy_ids"]}
    policies = [
        item for item in base["common"]["policies"] if item["id"] in selected_policy_ids
    ]
    found = {str(item["id"]) for item in policies}
    if found != selected_policy_ids:
        missing = ", ".join(sorted(selected_policy_ids - found))
        raise ValueError(f"baseline manifest references unknown policies: {missing}")

    common = deepcopy(base["common"])
    common["policies"] = policies
    common["record_return_series"] = True
    scenarios = []
    for variant in manifest["variants"]:
        override = deepcopy(variant.get("override", {}))
        if variant.get("overlay"):
            overlay = load_json(config_dir / str(variant["overlay"]))
            override = {**overlay, **override}
        scenarios.append(
            {
                "id": str(variant["id"]),
                "description": str(variant.get("description", "")),
                "override": override,
            }
        )
    analysis = deepcopy(base["analysis"])
    analysis["candidate"] = str(manifest["candidate"])
    analysis["baseline"] = str(manifest["baseline"])
    return {
        "project": str(manifest["project"]),
        "output_dir": str(manifest["output_dir"]),
        "seeds": deepcopy(manifest.get("seeds", base["seeds"])),
        "analysis": analysis,
        "common": common,
        "scenarios": scenarios,
    }


def _metric_table(result: dict[str, Any]) -> dict[str, Any]:
    metrics = (
        "rank_ic_mean",
        "sharpe",
        "cumulative_return",
        "long_only_cumulative_return",
        "benchmark_cumulative_return",
        "information_ratio",
        "annualized_alpha",
    )
    return {
        scenario_id: {
            policy_id: {
                metric: float(payload["metrics"][metric]["mean"])
                for metric in metrics
            }
            for policy_id, payload in scenario["aggregate"].items()
        }
        for scenario_id, scenario in result["scenarios"].items()
    }


def _write_report(evidence: dict[str, Any], path: Path) -> None:
    primary = evidence["primary_tests"]
    lines = [
        "# Fair Development Baseline Evidence",
        "",
        "This is development evidence on the already-consumed Size x Book-to-Market",
        "family. It is not an untouched holdout or a generalization claim.",
        "",
        "## Primary predeclared gates",
        "",
        "| Comparison | Annualized mean difference | 95% block-bootstrap CI | Holm p | Pass |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, payload in primary.items():
        ci = payload["annualized_mean_ci"]
        lines.append(
            f"| {name} | {payload['annualized_mean_difference']:.4f} | "
            f"[{ci[0]:.4f}, {ci[1]:.4f}] | {payload['holm_adjusted_p_value']:.4f} | "
            f"{'yes' if payload['passes_gate'] else 'no'} |"
        )
    lines.extend(["", f"Overall gate: **{'PASS' if evidence['gate_passed'] else 'FAIL'}**", ""])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = load_json(manifest_path)
    assembled = _assemble_config(manifest_path, manifest)
    output_dir = Path(str(manifest["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    assembled_path = output_dir / "assembled-config.json"
    assembled_path.write_text(
        json.dumps(assembled, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    result = run_preexperiment(assembled_path)

    scenario_id = str(manifest["primary_scenario"])
    candidate = str(manifest["candidate"])
    baseline = str(manifest["baseline"])
    _, candidate_returns = _policy_returns(
        result, scenario_id, candidate, "long_only_returns"
    )
    _, baseline_returns = _policy_returns(
        result, scenario_id, baseline, "long_only_returns"
    )
    _, benchmark_returns = _policy_returns(
        result, scenario_id, candidate, "benchmark_returns"
    )
    bootstrap = manifest["bootstrap"]
    comparison_inputs = {
        "candidate-minus-strong-baseline": (candidate_returns, baseline_returns),
        "candidate-minus-market-beta": (candidate_returns, benchmark_returns),
    }
    primary_tests = {
        name: circular_block_bootstrap_difference(
            first,
            second,
            annualization=int(manifest["annualization"]),
            block_length=int(bootstrap["block_length"]),
            samples=int(bootstrap["samples"]),
            seed=int(bootstrap["seed"]),
            confidence_level=float(bootstrap["confidence_level"]),
        )
        for name, (first, second) in comparison_inputs.items()
    }
    adjusted = holm_adjust(
        {name: float(payload["one_sided_p_value"]) for name, payload in primary_tests.items()}
    )
    alpha = float(bootstrap["family_wise_alpha"])
    for name, payload in primary_tests.items():
        payload["holm_adjusted_p_value"] = adjusted[name]
        payload["passes_gate"] = bool(
            payload["annualized_mean_difference"] > 0
            and payload["annualized_mean_ci"][0] > 0
            and adjusted[name] < alpha
        )

    evidence = {
        "evidence_scope": "consumed-development-family-only",
        "dataset_family": "Size x Book-to-Market",
        "source_hash": result["source_hash"],
        "config_hash": result["config_hash"],
        "fairness_contract": result["fairness_contract"],
        "primary_scenario": scenario_id,
        "candidate": candidate,
        "strong_baseline": baseline,
        "bootstrap_contract": bootstrap,
        "primary_tests": primary_tests,
        "gate_passed": all(item["passes_gate"] for item in primary_tests.values()),
        "metrics": _metric_table(result),
        "retained_action_ids": {
            variant: [
                run["expert_discovery"]["retained_action_ids"]
                if run["expert_discovery"] is not None
                else []
                for run in scenario["runs"]
            ]
            for variant, scenario in result["scenarios"].items()
        },
    }
    evidence_path = output_dir / "fair-baseline-evidence.json"
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_report(evidence, output_dir / "fair-baseline-report.md")
    print(json.dumps(evidence, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

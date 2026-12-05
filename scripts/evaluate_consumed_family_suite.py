"""Evaluate an equal-weight multi-family strategy on consumed development tasks."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scripts.evaluate_fair_baselines import _assemble_config, _policy_returns
except ModuleNotFoundError:  # Direct execution places scripts/ on sys.path.
    from evaluate_fair_baselines import _assemble_config, _policy_returns
from tacit_agent.config import load_json
from tacit_agent.statistics import circular_block_bootstrap_difference, holm_adjust
from tacit_agent.workflow import run_preexperiment


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "french_consumed_family_suite.json"


def _replace_secondary_feature(config: dict[str, Any], feature: str) -> None:
    common = config["common"]
    for action in common["actions"]:
        params = action["operator"].get("params", {})
        if "columns" in params:
            params["columns"] = [
                feature if value == "bm_rank" else value
                for value in params["columns"]
            ]
        model_params = action["model"].get("params", {})
        coefficients = model_params.get("coefficients")
        if coefficients and "bm_rank" in coefficients:
            coefficients[feature] = coefficients.pop("bm_rank")


def _portfolio_metrics(returns: np.ndarray, annualization: int) -> dict[str, float]:
    volatility = float(returns.std(ddof=1)) if returns.size > 1 else 0.0
    return {
        "observations": int(returns.size),
        "cumulative_return": float(np.prod(1.0 + returns) - 1.0),
        "annualized_return": float(returns.mean() * annualization),
        "annualized_volatility": float(volatility * np.sqrt(annualization)),
        "sharpe": (
            float(returns.mean() / volatility * np.sqrt(annualization))
            if volatility > 0
            else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    suite_path = args.config.resolve()
    suite = load_json(suite_path)
    base_manifest_path = suite_path.parent / str(suite["base_manifest"])
    base_manifest = load_json(base_manifest_path)
    output_root = Path(str(suite["output_dir"]))
    output_root.mkdir(parents=True, exist_ok=True)

    family_results: dict[str, Any] = {}
    candidate_streams: list[np.ndarray] = []
    baseline_streams: list[np.ndarray] = []
    benchmark_streams: list[np.ndarray] = []
    shared_dates: list[str] | None = None

    for family in suite["families"]:
        family_id = str(family["id"])
        manifest = deepcopy(base_manifest)
        manifest["project"] = f"{suite['project']}::{family_id}"
        manifest["output_dir"] = str(output_root / family_id)
        manifest["seeds"] = deepcopy(suite["seeds"])
        assembled = _assemble_config(base_manifest_path, manifest)
        provider = assembled["common"]["data_provider"]["params"]
        provider["portfolio_url"] = str(family["portfolio_url"])
        provider["secondary_rank_feature"] = str(family["secondary_rank_feature"])
        _replace_secondary_feature(assembled, str(family["secondary_rank_feature"]))
        assembled["scenarios"][0]["id"] = family_id
        family_output = output_root / family_id
        family_output.mkdir(parents=True, exist_ok=True)
        config_path = family_output / "assembled-config.json"
        config_path.write_text(
            json.dumps(assembled, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        result = run_preexperiment(config_path)
        candidate = str(manifest["candidate"])
        baseline = str(manifest["baseline"])
        dates, candidate_returns = _policy_returns(
            result, family_id, candidate, "long_only_returns"
        )
        baseline_dates, baseline_returns = _policy_returns(
            result, family_id, baseline, "long_only_returns"
        )
        benchmark_dates, benchmark_returns = _policy_returns(
            result, family_id, candidate, "benchmark_returns"
        )
        if dates != baseline_dates or dates != benchmark_dates:
            raise ValueError(f"unaligned traces inside family {family_id}")
        if shared_dates is None:
            shared_dates = dates
        elif dates != shared_dates:
            raise ValueError("family traces are not date-aligned")
        candidate_streams.append(candidate_returns)
        baseline_streams.append(baseline_returns)
        benchmark_streams.append(benchmark_returns)
        family_results[family_id] = {
            "candidate": _portfolio_metrics(candidate_returns, 12),
            "baseline": _portfolio_metrics(baseline_returns, 12),
            "benchmark": _portfolio_metrics(benchmark_returns, 12),
            "candidate_policy": candidate,
            "baseline_policy": baseline,
            "source_hash": result["source_hash"],
            "config_hash": result["config_hash"],
        }

    candidate_composite = np.mean(np.vstack(candidate_streams), axis=0)
    baseline_composite = np.mean(np.vstack(baseline_streams), axis=0)
    benchmark_matrix = np.vstack(benchmark_streams)
    if not np.allclose(benchmark_matrix, benchmark_matrix[0], atol=1e-12):
        raise ValueError("families do not share the same market benchmark")
    benchmark = benchmark_matrix[0]
    bootstrap = suite["bootstrap"]
    comparisons = {
        "candidate-minus-strong-baseline": circular_block_bootstrap_difference(
            candidate_composite,
            baseline_composite,
            annualization=int(bootstrap["annualization"]),
            block_length=int(bootstrap["block_length"]),
            samples=int(bootstrap["samples"]),
            seed=int(bootstrap["seed"]),
            confidence_level=float(bootstrap["confidence_level"]),
        ),
        "candidate-minus-market-beta": circular_block_bootstrap_difference(
            candidate_composite,
            benchmark,
            annualization=int(bootstrap["annualization"]),
            block_length=int(bootstrap["block_length"]),
            samples=int(bootstrap["samples"]),
            seed=int(bootstrap["seed"]),
            confidence_level=float(bootstrap["confidence_level"]),
        ),
    }
    adjusted = holm_adjust(
        {name: payload["one_sided_p_value"] for name, payload in comparisons.items()}
    )
    alpha = float(bootstrap["family_wise_alpha"])
    for name, payload in comparisons.items():
        payload["holm_adjusted_p_value"] = adjusted[name]
        payload["passes_gate"] = bool(
            payload["annualized_mean_difference"] > 0
            and payload["annualized_mean_ci"][0] > 0
            and adjusted[name] < alpha
        )
    evidence = {
        "status": "consumed-development-family-suite",
        "dates": shared_dates,
        "families": family_results,
        "composite": {
            "candidate": _portfolio_metrics(candidate_composite, 12),
            "baseline": _portfolio_metrics(baseline_composite, 12),
            "benchmark": _portfolio_metrics(benchmark, 12),
        },
        "comparisons": comparisons,
        "gate_passed": all(payload["passes_gate"] for payload in comparisons.values()),
        "bootstrap_contract": bootstrap,
    }
    evidence_path = output_root / "family-suite-evidence.json"
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(evidence, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

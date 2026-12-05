"""Evaluate a preregistered, immutable multi-family holdout suite."""

from __future__ import annotations

import argparse
import json
import subprocess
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
DEFAULT_MANIFEST = ROOT / "configs" / "french_typed_router_holdout_suite.json"


def _replace_secondary_feature(config: dict[str, Any], feature: str) -> None:
    for action in config["common"]["actions"]:
        operator_params = action["operator"].get("params", {})
        if "columns" in operator_params:
            operator_params["columns"] = [
                feature if value == "bm_rank" else value
                for value in operator_params["columns"]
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


def _validate_manifest(manifest: dict[str, Any]) -> None:
    required = {
        "algorithm_commit",
        "base_manifest",
        "bootstrap",
        "families",
        "frozen_paths",
        "minimum_annualized_difference",
        "output_dir",
        "project",
        "seeds",
    }
    missing = sorted(required - set(manifest))
    if missing:
        raise ValueError(f"holdout manifest is missing fields: {', '.join(missing)}")
    families = manifest["families"]
    if len(families) < 2:
        raise ValueError("a holdout suite needs at least two preregistered families")
    ids = [str(item["id"]) for item in families]
    if len(ids) != len(set(ids)):
        raise ValueError("holdout family ids must be unique")
    if len(manifest["seeds"]) != 1:
        raise ValueError("the frozen policy is deterministic and requires one seed")
    minimums = manifest["minimum_annualized_difference"]
    expected = {"candidate-minus-market-beta", "candidate-minus-strong-baseline"}
    if set(minimums) != expected:
        raise ValueError("minimum-effect keys must exactly match the primary tests")


def _assert_frozen_core(manifest: dict[str, Any]) -> None:
    command = [
        "git",
        "diff",
        "--quiet",
        str(manifest["algorithm_commit"]),
        "--",
        *[str(value) for value in manifest["frozen_paths"]],
    ]
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            "frozen algorithm paths differ from the preregistered algorithm commit"
        )


def _policy_audit(result: dict[str, Any], scenario_id: str, policy_id: str) -> Any:
    runs = result["scenarios"][scenario_id]["runs"]
    audits = [
        run["policies"][policy_id]["deployment"].get("policy_audit")
        for run in runs
    ]
    return audits[0] if len(audits) == 1 else audits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = load_json(manifest_path)
    _validate_manifest(manifest)
    _assert_frozen_core(manifest)

    output_root = Path(str(manifest["output_dir"]))
    evidence_path = output_root / "holdout-suite-evidence.json"
    if evidence_path.exists():
        raise FileExistsError(
            f"immutable holdout evidence already exists: {evidence_path}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    preregistration_path = output_root / "preregistration.json"
    if not preregistration_path.exists():
        preregistration_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    base_manifest_path = manifest_path.parent / str(manifest["base_manifest"])
    base_manifest = load_json(base_manifest_path)
    candidate = str(base_manifest["candidate"])
    baseline = str(base_manifest["baseline"])
    family_results: dict[str, Any] = {}
    candidate_streams: list[np.ndarray] = []
    baseline_streams: list[np.ndarray] = []
    benchmark_streams: list[np.ndarray] = []
    shared_dates: list[str] | None = None

    for family in manifest["families"]:
        family_id = str(family["id"])
        family_manifest = deepcopy(base_manifest)
        family_manifest["project"] = f"{manifest['project']}::{family_id}"
        family_manifest["output_dir"] = str(output_root / family_id)
        family_manifest["seeds"] = deepcopy(manifest["seeds"])
        assembled = _assemble_config(base_manifest_path, family_manifest)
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
            raise ValueError(f"unaligned policy traces inside family {family_id}")
        if shared_dates is None:
            shared_dates = dates
        elif dates != shared_dates:
            raise ValueError("preregistered families do not share the same test dates")

        candidate_streams.append(candidate_returns)
        baseline_streams.append(baseline_returns)
        benchmark_streams.append(benchmark_returns)
        family_results[family_id] = {
            "source": {
                "portfolio_url": str(family["portfolio_url"]),
                "secondary_rank_feature": str(family["secondary_rank_feature"]),
            },
            "candidate": _portfolio_metrics(candidate_returns, 12),
            "baseline": _portfolio_metrics(baseline_returns, 12),
            "benchmark": _portfolio_metrics(benchmark_returns, 12),
            "candidate_policy": candidate,
            "baseline_policy": baseline,
            "candidate_policy_audit": _policy_audit(result, family_id, candidate),
            "source_hash": result["source_hash"],
            "config_hash": result["config_hash"],
        }

    candidate_composite = np.mean(np.vstack(candidate_streams), axis=0)
    baseline_composite = np.mean(np.vstack(baseline_streams), axis=0)
    benchmark_matrix = np.vstack(benchmark_streams)
    if not np.allclose(benchmark_matrix, benchmark_matrix[0], atol=1e-12):
        raise ValueError("holdout families do not share the same market benchmark")
    benchmark = benchmark_matrix[0]

    bootstrap = manifest["bootstrap"]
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
    minimums = manifest["minimum_annualized_difference"]
    for name, payload in comparisons.items():
        minimum = float(minimums[name])
        payload["minimum_annualized_difference"] = minimum
        payload["holm_adjusted_p_value"] = adjusted[name]
        payload["passes_gate"] = bool(
            payload["annualized_mean_difference"] >= minimum
            and payload["annualized_mean_ci"][0] > 0.0
            and adjusted[name] < alpha
        )

    gate_passed = all(payload["passes_gate"] for payload in comparisons.values())
    evidence = {
        "status": "frozen-independent-holdout-suite",
        "verdict": "PASS" if gate_passed else "FAIL",
        "algorithm_commit": str(manifest["algorithm_commit"]),
        "hyperparameters_changed_after_holdout": False,
        "family_selection": "all preregistered families, equal weight, no exclusions",
        "dates": shared_dates,
        "families": family_results,
        "composite": {
            "candidate": _portfolio_metrics(candidate_composite, 12),
            "baseline": _portfolio_metrics(baseline_composite, 12),
            "benchmark": _portfolio_metrics(benchmark, 12),
        },
        "comparisons": comparisons,
        "gate_passed": gate_passed,
        "bootstrap_contract": bootstrap,
    }
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(evidence, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

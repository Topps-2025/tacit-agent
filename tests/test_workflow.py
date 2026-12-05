from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tacit_agent.config import load_json
from tacit_agent.contracts import ActionEvaluation, PanelData
from tacit_agent.evaluation import QuantileLongShortBacktester
from tacit_agent.workflow import (
    _evaluate_online_policy,
    _precompute_online_rewards,
    _prepare_scenario,
    _purge_unobservable_labels,
    _run_seed,
    run_preexperiment,
)


class _SwitchAfterFeedbackPolicy:
    def __init__(self) -> None:
        self.observed_rounds = 0

    def recommend(self, context_ids: tuple[str, ...]) -> dict[str, str]:
        action_id = "action-a" if self.observed_rounds == 0 else "action-b"
        return {context_id: action_id for context_id in context_ids}

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        del context_id, action_id, reward
        self.observed_rounds += 1

    def observe_full_information(
        self, context_id: str, rewards: dict[str, float]
    ) -> None:
        del context_id, rewards
        self.observed_rounds += 1


def test_forward_label_purge_removes_unobservable_tail_dates() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2025-01-31", "2025-01-31", "2025-02-28", "2025-02-28"]
            ),
            "value": [1, 2, 3, 4],
        }
    )

    purged = _purge_unobservable_labels(frame, "date", label_delay_periods=1)

    assert purged["date"].nunique() == 1
    assert purged["date"].max() == pd.Timestamp("2025-01-31")


def test_online_policy_receives_feedback_only_after_the_label_delay() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2025-01-31", "2025-01-31", "2025-02-28", "2025-02-28"]
            ),
            "asset": ["A", "B", "A", "B"],
            "context": ["regime"] * 4,
            "feature": [0.0] * 4,
            "target": [0.1, 0.0, 0.0, 0.1],
        }
    )
    panel = PanelData(frame=frame, feature_columns=("feature",))
    evaluations = {
        ("regime", "action-a"): ActionEvaluation(
            "regime",
            "action-a",
            (0.0,),
            0.0,
            np.asarray([1.0, 0.0, 1.0, 0.0]),
            frame.index.to_numpy(),
        ),
        ("regime", "action-b"): ActionEvaluation(
            "regime",
            "action-b",
            (0.0,),
            0.0,
            np.asarray([0.0, 1.0, 0.0, 1.0]),
            frame.index.to_numpy(),
        ),
    }
    rewards = _precompute_online_rewards(
        ("regime",),
        ("action-a", "action-b"),
        panel,
        frame,
        evaluations,
        {"metric": "top_quantile_long_only", "quantile": 0.25},
    )

    _, deployment = _evaluate_online_policy(
        _SwitchAfterFeedbackPolicy(),
        ("regime",),
        ("action-a", "action-b"),
        panel,
        frame,
        evaluations,
        QuantileLongShortBacktester(
            quantile=0.25, transaction_cost_bps=0.0, annualization=12
        ),
        {"metric": "top_quantile_long_only", "quantile": 0.25},
        label_delay_periods=1,
        feedback_mode="full_information",
        realized_rewards=rewards,
    )

    assert deployment["decisions"][0]["recommendation"] == "action-a"
    assert deployment["decisions"][1]["recommendation"] == "action-b"


def test_preexperiment_runs_from_configuration(tmp_path: Path) -> None:
    config = load_json("configs/preexperiment.json")
    config["output_dir"] = str(tmp_path / "output")
    config["seeds"] = [5]
    config["scenarios"] = config["scenarios"][:1]
    config["common"]["data_provider"]["params"]["periods"] = 80
    config["common"]["data_provider"]["params"]["assets"] = 20
    config["common"]["research_budget"] = 40
    forest_params = config["common"]["actions"][-1]["model"]["params"][
        "estimator_params"
    ]
    forest_params["n_estimators"] = 5
    forest_params["min_samples_leaf"] = 5
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    result = run_preexperiment(config_path)

    scenario = result["scenarios"]["heterogeneous"]
    assert result["fairness_contract"]["test_hidden_from_policy"] is True
    assert "contextual_ucb" in scenario["aggregate"]
    assert "rank_ic_mean" in scenario["comparison"]["metrics"]
    assert (tmp_path / "output" / "summary.json").exists()
    assert (tmp_path / "output" / "report.md").exists()


def test_prepared_predictions_use_current_policy_configuration(tmp_path: Path) -> None:
    config = load_json("configs/preexperiment.json")
    scenario = config["scenarios"][0]
    common = config["common"]
    common["data_provider"]["params"]["periods"] = 80
    common["data_provider"]["params"]["assets"] = 20
    common["actions"][-1]["model"]["params"]["estimator_params"]["n_estimators"] = 5
    common["actions"][-1]["model"]["params"]["estimator_params"]["min_samples_leaf"] = 5
    prepared = _prepare_scenario(scenario, common, 0)
    changed = json.loads(json.dumps(common))
    changed["research_budget"] = int(common["research_budget"]) + 1

    run = _run_seed(
        scenario,
        changed,
        config["analysis"],
        5,
        tmp_path / "graph.json",
        prepared=prepared,
    )

    assert len(run["policies"]["contextual_ucb"]["pull_counts"]) > 0
    total_pulls = sum(
        sum(actions.values())
        for actions in run["policies"]["contextual_ucb"]["pull_counts"].values()
    )
    assert total_pulls == changed["research_budget"]


def test_expert_discovery_expands_catalog_and_is_recorded_in_graph(
    tmp_path: Path,
) -> None:
    config = load_json("configs/expert_discovery_preexperiment.json")
    common = config["common"]
    scenario = config["scenarios"][1]
    common["data_provider"]["params"]["periods"] = 120
    common["data_provider"]["params"]["assets"] = 20
    common["research_budget"] = 12
    discovery_params = scenario["override"]["expert_discovery"]["params"]
    discovery_params["n_splits"] = 2
    discovery_params["validation_periods"] = 10
    discovery_params["minimum_train_periods"] = 40
    discovery_params["bootstrap_samples"] = 49
    discovery_params["fdr_level"] = 1.0

    prepared = _prepare_scenario(scenario, common, 7)
    graph_path = tmp_path / "discovery-graph.json"
    run = _run_seed(
        scenario,
        common,
        config["analysis"],
        7,
        graph_path,
        prepared=prepared,
    )

    assert len(prepared["actions"]) > len(prepared["base_action_ids"])
    assert prepared["expert_discovery"]["retained_action_ids"]
    assert run["expert_discovery"]["records"]
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    assert any(node["type"] == "CandidateExpert" for node in graph["nodes"])
    assert any(edge["relation"] == "RETAINED_AS" for edge in graph["edges"])

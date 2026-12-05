from __future__ import annotations

import numpy as np
import pandas as pd

from tacit_agent.contracts import ActionDefinition, PanelData
from tacit_agent.discovery import (
    CompositionalExpertGenerator,
    TrainingOnlyExpertDiscovery,
)


def _ridge_spec() -> dict[str, object]:
    return {
        "entrypoint": "tacit_agent.models:SklearnRegressorAdapter",
        "params": {
            "estimator_entrypoint": "sklearn.linear_model:Ridge",
            "estimator_params": {"alpha": 1.0},
            "standardize": True,
        },
    }


def _periodic_panel(seed: int = 7) -> PanelData:
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    for date in pd.date_range("2010-01-31", periods=120, freq="ME"):
        values = rng.uniform(-np.pi, np.pi, size=40)
        noise = rng.normal(0.0, 0.01, size=40)
        for asset_index, (value, epsilon) in enumerate(zip(values, noise)):
            records.append(
                {
                    "date": date,
                    "asset": f"asset-{asset_index:02d}",
                    "context": "periodic",
                    "x0": float(value),
                    "target": float(0.05 * np.sin(2.0 * value) + epsilon),
                }
            )
    panel = PanelData(pd.DataFrame(records), feature_columns=("x0",))
    panel.validate()
    return panel


def _base_action() -> ActionDefinition:
    return ActionDefinition(
        action_id="raw-ridge",
        operator={
            "entrypoint": "tacit_agent.factors:IdentityOperator",
            "params": {"columns": ["x0"]},
        },
        model=_ridge_spec(),
        metadata={"representation": "identity", "model_family": "linear"},
    )


def _linear_periodic_panel(seed: int = 19) -> PanelData:
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    for date in pd.date_range("2010-01-31", periods=120, freq="ME"):
        linear = rng.normal(size=40)
        periodic = rng.uniform(-np.pi, np.pi, size=40)
        noise = rng.normal(0.0, 0.01, size=40)
        for asset_index, values in enumerate(zip(linear, periodic, noise)):
            x0, x1, epsilon = values
            records.append(
                {
                    "date": date,
                    "asset": f"asset-{asset_index:02d}",
                    "context": "mixed",
                    "x0": float(x0),
                    "x1": float(x1),
                    "target": float(
                        0.04 * x0 + 0.05 * np.sin(2.0 * x1) + epsilon
                    ),
                }
            )
    panel = PanelData(pd.DataFrame(records), feature_columns=("x0", "x1"))
    panel.validate()
    return panel


def test_generator_deduplicates_existing_experts_and_uses_finite_grammar() -> None:
    panel = _periodic_panel()
    generator = CompositionalExpertGenerator(
        model_templates=[{"model_family": "linear", "model": _ridge_spec()}],
        operator_families=["identity", "sine"],
        sine_frequencies=[2.0],
        max_candidates=4,
    )

    proposals = generator.generate(panel, panel.frame, (_base_action(),))

    assert len(proposals) == 1
    assert proposals[0].action.metadata["representation"] == "periodic"
    assert proposals[0].action.action_id.startswith("discovered-periodic-")


def test_training_only_discovery_retains_missing_periodic_expert() -> None:
    panel = _periodic_panel()
    discovery = TrainingOnlyExpertDiscovery(
        generator={
            "entrypoint": "tacit_agent.discovery:CompositionalExpertGenerator",
            "params": {
                "model_templates": [
                    {"model_family": "linear", "model": _ridge_spec()}
                ],
                "operator_families": ["identity", "sine"],
                "sine_frequencies": [2.0],
                "max_candidates": 4,
            },
        },
        n_splits=3,
        validation_periods=15,
        minimum_train_periods=60,
        label_delay_periods=1,
        minimum_effect=0.1,
        fdr_level=0.1,
        bootstrap_samples=199,
        bootstrap_block_length=3,
        max_retained=2,
        seed=11,
    )

    result = discovery.discover(panel, panel.frame, (_base_action(),), fit_scope="global")

    assert len(result.retained_actions) == 1
    assert result.retained_actions[0].metadata["representation"] == "periodic"
    retained = next(record for record in result.records if record["status"] == "retained")
    assert retained["supporting_contexts"] == ["periodic"]
    assert retained["operator"]["entrypoint"] == "tacit_agent.factors:SineOperator"
    assert retained["tests"][0]["effect"] > 0.5
    assert retained["tests"][0]["adjusted_p_value"] <= 0.1


def test_residual_augmentation_preserves_parent_features_and_is_retained() -> None:
    panel = _linear_periodic_panel()
    base = ActionDefinition(
        action_id="full-ridge",
        operator={
            "entrypoint": "tacit_agent.factors:IdentityOperator",
            "params": {"columns": ["x0", "x1"]},
        },
        model=_ridge_spec(),
        metadata={"representation": "full", "model_family": "linear"},
    )
    discovery = TrainingOnlyExpertDiscovery(
        generator={
            "entrypoint": "tacit_agent.discovery:CompositionalExpertGenerator",
            "params": {
                "model_templates": [
                    {"model_family": "linear", "model": _ridge_spec()}
                ],
                "operator_families": ["sine"],
                "sine_frequencies": [2.0],
                "max_candidates": 1,
                "ranking": "residual_diagnostic",
                "augmentation_base_operator": {
                    "entrypoint": "tacit_agent.factors:IdentityOperator",
                    "params": {},
                },
                "residual_parent_action_id": "full-ridge",
            },
        },
        n_splits=3,
        validation_periods=15,
        minimum_train_periods=60,
        label_delay_periods=1,
        minimum_effect=0.1,
        fdr_level=0.1,
        bootstrap_samples=199,
        max_retained=1,
        seed=23,
        comparison_mode="declared_parent",
    )

    result = discovery.discover(panel, panel.frame, (base,), fit_scope="global")

    assert len(result.retained_actions) == 1
    retained = result.retained_actions[0]
    assert retained.operator["entrypoint"] == "tacit_agent.factors:FeatureUnionOperator"
    assert retained.metadata["residual_parent_action_id"] == "full-ridge"
    assert result.records[0]["proposal_reason"] == (
        "proposal-window residual diagnostic"
    )
    assert result.records[0]["tests"][0]["effect"] > 0.1
    assert result.records[0]["tests"][0]["incumbent_action_id"] == "full-ridge"
    assert result.records[0]["tests"][0]["comparison_mode"] == "declared_parent"


def test_bh_adjustment_is_monotone_in_sorted_p_values() -> None:
    adjusted = TrainingOnlyExpertDiscovery._bh_adjust([0.03, 0.001, 0.02, 0.5])
    ordered = sorted(zip([0.03, 0.001, 0.02, 0.5], adjusted))

    assert [value for _, value in ordered] == sorted(value for _, value in ordered)
    assert adjusted[1] <= adjusted[2] <= adjusted[0] <= adjusted[3]

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tacit_agent.config import deep_merge
from tacit_agent.data import (
    CSVPanelProvider,
    French25MonthlyProvider,
    RatioTemporalSplitter,
    SyntheticPanelProvider,
)
from tacit_agent.factors import IdentityOperator
from tacit_agent.plugins import instantiate


def test_plugin_instantiation_is_entrypoint_driven() -> None:
    plugin = instantiate(
        {
            "entrypoint": "tacit_agent.factors:IdentityOperator",
            "params": {"columns": ["x0"]},
        }
    )
    assert isinstance(plugin, IdentityOperator)
    assert plugin.columns == ["x0"]


def test_deep_merge_replaces_lists_without_mutating_inputs() -> None:
    base = {"provider": {"params": {"contexts": ["a", "b"], "seed": 1}}}
    override = {"provider": {"params": {"contexts": ["c"]}}}

    merged = deep_merge(base, override)

    assert merged["provider"]["params"]["contexts"] == ["c"]
    assert merged["provider"]["params"]["seed"] == 1
    assert base["provider"]["params"]["contexts"] == ["a", "b"]


def test_temporal_split_has_no_date_overlap() -> None:
    provider = SyntheticPanelProvider(
        seed=1,
        periods=40,
        assets=12,
        feature_names=["x0"],
        context_schedule="balanced_blocks",
        contexts=[
            {
                "name": "a",
                "signal_terms": [
                    {"type": "linear", "feature": "x0", "coefficient": 0.01}
                ],
            },
            {
                "name": "b",
                "signal_terms": [
                    {"type": "linear", "feature": "x0", "coefficient": 0.01}
                ],
            },
        ],
    )
    panel = provider.load()
    split = RatioTemporalSplitter(0.5, 0.25).split(panel)

    train_dates = set(split.train["date"])
    validation_dates = set(split.validation["date"])
    test_dates = set(split.test["date"])
    assert train_dates.isdisjoint(validation_dates)
    assert train_dates.isdisjoint(test_dates)
    assert validation_dates.isdisjoint(test_dates)
    assert max(train_dates) < min(validation_dates) < min(test_dates)


def test_unknown_signal_term_is_rejected() -> None:
    provider = SyntheticPanelProvider(
        seed=1,
        periods=30,
        assets=10,
        feature_names=["x0"],
        contexts=[{"name": "bad", "signal_terms": [{"type": "unknown"}]}],
    )
    with pytest.raises(ValueError, match="unsupported synthetic signal term"):
        provider.load()


def test_csv_provider_uses_configured_column_contract(tmp_path: Path) -> None:
    source = tmp_path / "panel.csv"
    pd.DataFrame(
        {
            "timestamp": ["2025-01-01", "2025-01-01"],
            "symbol": ["A", "B"],
            "feature": [0.1, 0.2],
            "future_return": [0.01, -0.01],
            "segment": ["value", "value"],
        }
    ).to_csv(source, index=False)

    panel = CSVPanelProvider(
        path=str(source),
        feature_columns=["feature"],
        date_column="timestamp",
        asset_column="symbol",
        target_column="future_return",
        context_column="segment",
    ).load()

    assert panel.feature_columns == ("feature",)
    assert panel.date_column == "timestamp"
    assert str(panel.frame["timestamp"].dtype).startswith("datetime64")


def test_french_provider_rejects_unknown_context_mode() -> None:
    with pytest.raises(ValueError, match="context_mode"):
        French25MonthlyProvider(
            portfolio_url="https://example.test/portfolios.zip",
            factors_url="https://example.test/factors.zip",
            cache_dir="unused",
            context_mode="unknown",
        )

"""Framework-level data contracts shared by plugins and workflows."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class PanelData:
    """A point-in-time panel with features, target, and observable context."""

    frame: pd.DataFrame
    feature_columns: tuple[str, ...]
    date_column: str = "date"
    asset_column: str = "asset"
    target_column: str = "target"
    context_column: str = "context"
    benchmark_column: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        required = {
            self.date_column,
            self.asset_column,
            self.target_column,
            self.context_column,
            *self.feature_columns,
        }
        if self.benchmark_column is not None:
            required.add(self.benchmark_column)
        missing = sorted(required.difference(self.frame.columns))
        if missing:
            raise ValueError(f"panel is missing columns: {missing}")
        if self.frame.empty:
            raise ValueError("panel must not be empty")
        duplicate = self.frame.duplicated([self.date_column, self.asset_column]).any()
        if duplicate:
            raise ValueError("panel contains duplicate date-asset rows")
        if self.frame[list(required)].isna().any().any():
            raise ValueError("panel contains missing required values")


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    date_column: str

    def validate(self) -> None:
        train_dates = set(self.train[self.date_column])
        validation_dates = set(self.validation[self.date_column])
        test_dates = set(self.test[self.date_column])
        if (
            train_dates & validation_dates
            or train_dates & test_dates
            or validation_dates & test_dates
        ):
            raise ValueError("temporal split contains overlapping dates")
        if max(train_dates) >= min(validation_dates) or max(validation_dates) >= min(test_dates):
            raise ValueError("temporal split is not ordered train -> validation -> test")


@dataclass(frozen=True, slots=True)
class ActionDefinition:
    action_id: str
    operator: dict[str, Any]
    model: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FittedAction:
    action_id: str
    operator: "FactorOperator"
    model: "ModelAdapter"


@dataclass(frozen=True, slots=True)
class ActionEvaluation:
    context_id: str
    action_id: str
    validation_rewards: tuple[float, ...]
    validation_mean: float
    test_predictions: np.ndarray
    test_row_index: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PolicyRun:
    policy_id: str
    selections: dict[str, str | dict[str, float]]
    cumulative_validation_reward: float
    history: tuple[dict[str, Any], ...]
    pull_counts: dict[str, dict[str, int]]


@runtime_checkable
class DataProvider(Protocol):
    def load(self) -> PanelData: ...


@runtime_checkable
class FactorOperator(Protocol):
    def fit(self, frame: pd.DataFrame, feature_columns: tuple[str, ...]) -> "FactorOperator": ...

    def transform(self, frame: pd.DataFrame, feature_columns: tuple[str, ...]) -> pd.DataFrame: ...


@runtime_checkable
class ModelAdapter(Protocol):
    def fit(self, features: pd.DataFrame, target: pd.Series) -> "ModelAdapter": ...

    def predict(self, features: pd.DataFrame) -> np.ndarray: ...


@runtime_checkable
class ResearchPolicy(Protocol):
    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None: ...

    def select(self, context_id: str) -> str: ...

    def update(self, context_id: str, action_id: str, reward: float) -> None: ...

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]: ...

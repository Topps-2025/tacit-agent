"""Configurable factor-representation operators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from tacit_agent.plugins import instantiate


@dataclass(slots=True)
class FeatureUnionOperator:
    """Fit atomic child operators and concatenate their feature branches."""

    operators: list[dict[str, Any]]
    prefix_outputs: bool = True
    _fitted_operators: list[Any] = field(default_factory=list, init=False, repr=False)

    def fit(
        self, frame: pd.DataFrame, feature_columns: tuple[str, ...]
    ) -> "FeatureUnionOperator":
        if not self.operators:
            raise ValueError("feature union requires at least one child operator")
        self._fitted_operators = []
        for operator_spec in self.operators:
            operator = instantiate(operator_spec)
            operator.fit(frame, feature_columns)
            self._fitted_operators.append(operator)
        return self

    def transform(
        self, frame: pd.DataFrame, feature_columns: tuple[str, ...]
    ) -> pd.DataFrame:
        if not self._fitted_operators:
            raise RuntimeError("feature union has not been fitted")
        branches: list[pd.DataFrame] = []
        for branch_index, operator in enumerate(self._fitted_operators):
            transformed = operator.transform(frame, feature_columns)
            if self.prefix_outputs:
                transformed = transformed.rename(
                    columns={
                        column: f"branch_{branch_index}__{column}"
                        for column in transformed.columns
                    }
                )
            branches.append(transformed)
        return pd.concat(branches, axis=1)


@dataclass(slots=True)
class IdentityOperator:
    columns: list[str] | None = None

    def fit(
        self, frame: pd.DataFrame, feature_columns: tuple[str, ...]
    ) -> "IdentityOperator":
        selected = self.columns or list(feature_columns)
        missing = sorted(set(selected).difference(frame.columns))
        if missing:
            raise ValueError(f"identity operator is missing columns: {missing}")
        return self

    def transform(
        self, frame: pd.DataFrame, feature_columns: tuple[str, ...]
    ) -> pd.DataFrame:
        selected = self.columns or list(feature_columns)
        return frame[selected].astype(float).copy()


@dataclass(slots=True)
class InteractionOperator:
    pairs: list[list[str]]
    include_original: bool = False

    def fit(
        self, frame: pd.DataFrame, feature_columns: tuple[str, ...]
    ) -> "InteractionOperator":
        requested = {name for pair in self.pairs for name in pair}
        missing = sorted(requested.difference(frame.columns))
        if missing:
            raise ValueError(f"interaction operator is missing columns: {missing}")
        return self

    def transform(
        self, frame: pd.DataFrame, feature_columns: tuple[str, ...]
    ) -> pd.DataFrame:
        result = (
            frame[list(feature_columns)].astype(float).copy()
            if self.include_original
            else pd.DataFrame(index=frame.index)
        )
        for left, right in self.pairs:
            result[f"{left}__x__{right}"] = frame[left].astype(float) * frame[right].astype(float)
        return result


@dataclass(slots=True)
class HingeOperator:
    feature: str
    thresholds: list[float]
    include_original: bool = False

    def fit(self, frame: pd.DataFrame, feature_columns: tuple[str, ...]) -> "HingeOperator":
        if self.feature not in frame.columns:
            raise ValueError(f"hinge operator is missing column: {self.feature}")
        return self

    def transform(
        self, frame: pd.DataFrame, feature_columns: tuple[str, ...]
    ) -> pd.DataFrame:
        result = (
            frame[list(feature_columns)].astype(float).copy()
            if self.include_original
            else pd.DataFrame(index=frame.index)
        )
        values = frame[self.feature].astype(float).to_numpy()
        for threshold in self.thresholds:
            result[f"{self.feature}__hinge_pos__{threshold:g}"] = np.maximum(
                values - threshold, 0.0
            )
            result[f"{self.feature}__hinge_neg__{threshold:g}"] = np.maximum(
                threshold - values, 0.0
            )
        return result


@dataclass(slots=True)
class SineOperator:
    feature: str
    frequencies: list[float]
    include_original: bool = False

    def fit(self, frame: pd.DataFrame, feature_columns: tuple[str, ...]) -> "SineOperator":
        if self.feature not in frame.columns:
            raise ValueError(f"sine operator is missing column: {self.feature}")
        return self

    def transform(
        self, frame: pd.DataFrame, feature_columns: tuple[str, ...]
    ) -> pd.DataFrame:
        result = (
            frame[list(feature_columns)].astype(float).copy()
            if self.include_original
            else pd.DataFrame(index=frame.index)
        )
        values = frame[self.feature].astype(float).to_numpy()
        for frequency in self.frequencies:
            result[f"{self.feature}__sin__{frequency:g}"] = np.sin(frequency * values)
            result[f"{self.feature}__cos__{frequency:g}"] = np.cos(frequency * values)
        return result

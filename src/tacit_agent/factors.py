"""Configurable factor-representation operators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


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

"""Model adapters with a uniform fit/predict contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tacit_agent.plugins import load_object
from tacit_agent.plugins import instantiate


@dataclass(slots=True)
class SklearnRegressorAdapter:
    """Instantiate any scikit-learn-compatible regressor from configuration."""

    estimator_entrypoint: str
    estimator_params: dict[str, Any] = field(default_factory=dict)
    standardize: bool = False
    _model: Any = field(default=None, init=False, repr=False)

    def fit(
        self, features: pd.DataFrame, target: pd.Series
    ) -> "SklearnRegressorAdapter":
        estimator_class = load_object(self.estimator_entrypoint)
        estimator = estimator_class(**self.estimator_params)
        self._model = (
            Pipeline([("scale", StandardScaler()), ("model", estimator)])
            if self.standardize
            else estimator
        )
        self._model.fit(features, target)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("model has not been fitted")
        return np.asarray(self._model.predict(features), dtype=float)


@dataclass(slots=True)
class ConfiguredLinearScoreModel:
    """A target-free, configuration-defined factor score baseline."""

    coefficients: dict[str, float]
    intercept: float = 0.0
    _columns: tuple[str, ...] = field(default=(), init=False, repr=False)

    def fit(
        self, features: pd.DataFrame, target: pd.Series
    ) -> "ConfiguredLinearScoreModel":
        del target
        missing = sorted(set(self.coefficients).difference(features.columns))
        if missing:
            raise ValueError(f"configured score is missing columns: {missing}")
        self._columns = tuple(features.columns)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if not self._columns:
            raise RuntimeError("model has not been fitted")
        values = np.full(len(features), self.intercept, dtype=float)
        for column, coefficient in self.coefficients.items():
            values += float(coefficient) * features[column].to_numpy(dtype=float)
        return values


@dataclass(slots=True)
class ResidualAdditiveRegressor:
    """Preserve a parent predictor and learn a shrinkable residual branch."""

    base_model: dict[str, Any]
    residual_model: dict[str, Any]
    base_prefix: str = "branch_0__"
    residual_prefix: str = "branch_1__"
    residual_weight: float = 1.0
    _base: Any = field(default=None, init=False, repr=False)
    _residual: Any = field(default=None, init=False, repr=False)
    _base_columns: tuple[str, ...] = field(default=(), init=False, repr=False)
    _residual_columns: tuple[str, ...] = field(default=(), init=False, repr=False)

    def fit(
        self, features: pd.DataFrame, target: pd.Series
    ) -> "ResidualAdditiveRegressor":
        if self.residual_weight < 0:
            raise ValueError("residual_weight must be non-negative")
        self._base_columns = tuple(
            column for column in features.columns if column.startswith(self.base_prefix)
        )
        self._residual_columns = tuple(
            column
            for column in features.columns
            if column.startswith(self.residual_prefix)
        )
        if not self._base_columns or not self._residual_columns:
            raise ValueError(
                "residual additive model requires non-empty base and residual branches"
            )
        self._base = instantiate(self.base_model)
        self._residual = instantiate(self.residual_model)
        base_features = features.loc[:, self._base_columns]
        residual_features = features.loc[:, self._residual_columns]
        self._base.fit(base_features, target)
        base_predictions = self._base.predict(base_features)
        residual_target = pd.Series(
            target.to_numpy(dtype=float) - base_predictions,
            index=target.index,
        )
        self._residual.fit(residual_features, residual_target)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self._base is None or self._residual is None:
            raise RuntimeError("model has not been fitted")
        missing = sorted(
            set(self._base_columns + self._residual_columns).difference(features.columns)
        )
        if missing:
            raise ValueError(f"residual additive model is missing columns: {missing}")
        base_predictions = self._base.predict(features.loc[:, self._base_columns])
        residual_predictions = self._residual.predict(
            features.loc[:, self._residual_columns]
        )
        return np.asarray(
            base_predictions + self.residual_weight * residual_predictions,
            dtype=float,
        )


@dataclass(slots=True)
class RidgeModel:
    alpha: float = 1.0
    _model: Pipeline | None = field(default=None, init=False, repr=False)

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "RidgeModel":
        self._model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", Ridge(alpha=self.alpha)),
            ]
        )
        self._model.fit(features, target)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("model has not been fitted")
        return np.asarray(self._model.predict(features), dtype=float)


@dataclass(slots=True)
class RandomForestModel:
    n_estimators: int = 50
    max_depth: int | None = 5
    min_samples_leaf: int = 20
    max_features: float | str | None = 1.0
    random_state: int = 0
    n_jobs: int = 1
    _model: RandomForestRegressor | None = field(default=None, init=False, repr=False)

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "RandomForestModel":
        params: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
        }
        self._model = RandomForestRegressor(**params)
        self._model.fit(features, target)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("model has not been fitted")
        return np.asarray(self._model.predict(features), dtype=float)

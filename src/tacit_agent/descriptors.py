"""Training-only descriptors for graph-aware context-action policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from tacit_agent.contracts import ActionDefinition, PanelData
from tacit_agent.evaluation import rank_ic_by_date, top_quantile_long_only_rewards
from tacit_agent.plugins import instantiate


def _replace_seed_marker(value: Any, seed: int) -> Any:
    if isinstance(value, dict):
        return {key: _replace_seed_marker(item, seed) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_seed_marker(item, seed) for item in value]
    return seed if value == "${seed}" else value


@dataclass(slots=True)
class RepresentationDiagnosticEncoder:
    """Score configured representation probes using training data only."""

    probes: list[dict[str, Any]]
    metadata_fields: list[str]
    absolute_correlation: bool = True

    def encode(
        self,
        panel: PanelData,
        train: pd.DataFrame,
        actions: tuple[ActionDefinition, ...],
    ) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
        contexts = sorted(train[panel.context_column].astype(str).unique())
        context_features: dict[str, dict[str, float]] = {}
        for context_id in contexts:
            subset = train[train[panel.context_column].astype(str) == context_id]
            scores: dict[str, float] = {}
            for probe in self.probes:
                probe_id = str(probe["id"])
                operator = instantiate(probe["operator"])
                operator.fit(subset, panel.feature_columns)
                transformed = operator.transform(subset, panel.feature_columns)
                correlations = transformed.corrwith(subset[panel.target_column]).replace(
                    [np.inf, -np.inf], np.nan
                )
                value = float(correlations.abs().max()) if self.absolute_correlation else float(
                    correlations.max()
                )
                scores[f"representation::{probe_id}"] = 0.0 if np.isnan(value) else value
            context_features[context_id] = scores

        categories = {
            field: sorted(
                {
                    str(action.metadata.get(field, "unspecified"))
                    for action in actions
                }
            )
            for field in self.metadata_fields
        }
        action_features: dict[str, dict[str, float]] = {}
        for action in actions:
            features: dict[str, float] = {}
            for field, values in categories.items():
                selected = str(action.metadata.get(field, "unspecified"))
                for value in values:
                    features[f"{field}::{value}"] = 1.0 if value == selected else 0.0
            action_features[action.action_id] = features
        return context_features, action_features


@dataclass(slots=True)
class CrossValidatedActionPriorEncoder:
    """Extract hierarchical tacit priors from purged training-only OOS trials."""

    n_splits: int = 4
    validation_periods: int = 24
    minimum_train_periods: int = 120
    label_delay_periods: int = 1
    shrinkage: float = 12.0
    stability_penalty: float = 1.0
    reward_metric: str = "rank_ic"
    reward_quantile: float = 0.1
    metadata_fields: list[str] | None = None
    seed: int = 0

    def _folds(self, dates: list[pd.Timestamp]) -> list[tuple[list[Any], list[Any]]]:
        if self.n_splits <= 0 or self.validation_periods <= 0:
            raise ValueError("n_splits and validation_periods must be positive")
        required = self.minimum_train_periods + self.n_splits * self.validation_periods
        if len(dates) < required:
            raise ValueError(
                "training history is too short for the configured expanding OOS folds"
            )
        first_validation = len(dates) - self.n_splits * self.validation_periods
        folds: list[tuple[list[Any], list[Any]]] = []
        for split_index in range(self.n_splits):
            start = first_validation + split_index * self.validation_periods
            stop = start + self.validation_periods
            fit_dates = dates[:start]
            if self.label_delay_periods > 0:
                if len(fit_dates) <= self.label_delay_periods:
                    raise ValueError("label delay leaves an empty inner training fold")
                fit_dates = fit_dates[: -self.label_delay_periods]
            folds.append((fit_dates, dates[start:stop]))
        return folds

    def encode(
        self,
        panel: PanelData,
        train: pd.DataFrame,
        actions: tuple[ActionDefinition, ...],
    ) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
        dates = list(sorted(train[panel.date_column].unique()))
        folds = self._folds(dates)
        contexts = sorted(train[panel.context_column].astype(str).unique())
        evidence: dict[str, dict[str, list[float]]] = {
            context_id: {action.action_id: [] for action in actions}
            for context_id in contexts
        }

        for fit_dates, validation_dates in folds:
            fit_frame = train[train[panel.date_column].isin(fit_dates)]
            validation_frame = train[train[panel.date_column].isin(validation_dates)]
            for action in actions:
                operator = instantiate(_replace_seed_marker(action.operator, self.seed))
                model = instantiate(_replace_seed_marker(action.model, self.seed))
                operator.fit(fit_frame, panel.feature_columns)
                fit_features = operator.transform(fit_frame, panel.feature_columns)
                validation_features = operator.transform(
                    validation_frame, panel.feature_columns
                )
                model.fit(fit_features, fit_frame[panel.target_column])
                predictions = model.predict(validation_features)
                scored = validation_frame[[panel.context_column]].copy()
                scored["prediction"] = predictions
                for context_id in contexts:
                    mask = scored[panel.context_column].astype(str) == context_id
                    if not mask.any():
                        continue
                    subset = validation_frame.loc[mask]
                    if self.reward_metric == "rank_ic":
                        rewards = rank_ic_by_date(
                            subset,
                            scored.loc[mask, "prediction"].to_numpy(),
                            panel.date_column,
                            panel.target_column,
                        )
                    elif self.reward_metric == "top_quantile_long_only":
                        rewards = top_quantile_long_only_rewards(
                            subset,
                            scored.loc[mask, "prediction"].to_numpy(),
                            panel.date_column,
                            panel.target_column,
                            self.reward_quantile,
                        )
                    else:
                        raise ValueError(
                            f"unsupported descriptor reward metric: {self.reward_metric}"
                        )
                    evidence[context_id][action.action_id].extend(
                        float(value) for value in rewards.to_numpy()
                    )

        fields = self.metadata_fields or []
        context_features: dict[str, dict[str, float]] = {}
        for context_id in contexts:
            direct_scores: dict[str, float] = {}
            for action in actions:
                values = evidence[context_id][action.action_id]
                raw_mean = float(np.mean(values)) if values else 0.0
                if self.stability_penalty < 0:
                    raise ValueError("stability_penalty must be non-negative")
                standard_error = (
                    float(np.std(values, ddof=1) / np.sqrt(len(values)))
                    if len(values) > 1
                    else 0.0
                )
                risk_adjusted = raw_mean - self.stability_penalty * standard_error
                reliability = len(values) / (len(values) + max(self.shrinkage, 0.0))
                direct_scores[action.action_id] = risk_adjusted * reliability
            features = {
                f"action_prior::{action_id}": score
                for action_id, score in direct_scores.items()
            }
            for field_name in fields:
                categories = sorted(
                    {
                        str(action.metadata.get(field_name, "unspecified"))
                        for action in actions
                    }
                )
                for category in categories:
                    members = [
                        action.action_id
                        for action in actions
                        if str(action.metadata.get(field_name, "unspecified"))
                        == category
                    ]
                    features[f"{field_name}::{category}"] = float(
                        np.mean([direct_scores[action_id] for action_id in members])
                    )
            context_features[context_id] = features

        action_features: dict[str, dict[str, float]] = {}
        for action in actions:
            features = {f"action_prior::{action.action_id}": 1.0}
            for parent_action_id in action.metadata.get("parent_action_ids", []):
                features[f"parent_action::{parent_action_id}"] = 1.0
            for field_name in fields:
                category = str(action.metadata.get(field_name, "unspecified"))
                features[f"{field_name}::{category}"] = 1.0
            action_features[action.action_id] = features
        return context_features, action_features

"""Leakage-safe construction and retention of factor-model experts.

The discovery layer deliberately separates two stages inside the outer training
split. A proposal window may construct a finite, schema-constrained candidate
catalog. Later purged expanding folds decide which candidates are retained.
Test data never participates in either stage.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from tacit_agent.contracts import ActionDefinition, PanelData
from tacit_agent.evaluation import rank_ic_by_date, top_quantile_long_only_rewards
from tacit_agent.plugins import instantiate


def _canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _replace_seed_marker(value: Any, seed: int) -> Any:
    if isinstance(value, dict):
        return {key: _replace_seed_marker(item, seed) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_seed_marker(item, seed) for item in value]
    return seed if value == "${seed}" else value


def _action_signature(action: ActionDefinition) -> str:
    return _canonical_hash({"operator": action.operator, "model": action.model})


@dataclass(frozen=True, slots=True)
class ExpertProposal:
    """A candidate expert plus its training-only proposal evidence."""

    action: ActionDefinition
    proposal_score: float
    parent_action_ids: tuple[str, ...]
    proposal_reason: str


@dataclass(frozen=True, slots=True)
class ExpertDiscoveryResult:
    """Serializable result of a training-only expert-discovery run."""

    retained_actions: tuple[ActionDefinition, ...]
    records: tuple[dict[str, Any], ...]
    proposal_dates: int
    validation_dates: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "retained_action_ids": [action.action_id for action in self.retained_actions],
            "proposal_dates": self.proposal_dates,
            "validation_dates": self.validation_dates,
            "records": list(self.records),
        }


@dataclass(slots=True)
class CompositionalExpertGenerator:
    """Construct a finite expert catalog from safe operator/model primitives."""

    model_templates: list[dict[str, Any]]
    operator_families: list[str] = field(
        default_factory=lambda: ["identity", "interaction", "hinge", "sine"]
    )
    hinge_quantiles: list[float] = field(default_factory=lambda: [0.25, 0.5, 0.75])
    sine_frequencies: list[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    include_original: bool = False
    max_candidates: int = 32
    maximum_interactions: int = 24
    ranking: str = "diagnostic"
    augmentation_base_operator: dict[str, Any] | None = None
    residual_parent_action_id: str | None = None

    def __post_init__(self) -> None:
        allowed = {"identity", "interaction", "hinge", "sine"}
        unknown = sorted(set(self.operator_families).difference(allowed))
        if unknown:
            raise ValueError(f"unsupported operator families: {unknown}")
        if not self.model_templates:
            raise ValueError("model_templates must not be empty")
        if self.max_candidates <= 0 or self.maximum_interactions < 0:
            raise ValueError("candidate limits must be positive")
        if self.ranking not in {"diagnostic", "residual_diagnostic", "canonical"}:
            raise ValueError(
                "ranking must be 'diagnostic', 'residual_diagnostic', or 'canonical'"
            )
        if self.ranking == "residual_diagnostic" and not self.residual_parent_action_id:
            raise ValueError(
                "residual_parent_action_id is required for residual_diagnostic ranking"
            )
        if any(not 0 < value < 1 for value in self.hinge_quantiles):
            raise ValueError("hinge_quantiles must lie in (0, 1)")

    @staticmethod
    def _operator_score(
        panel: PanelData,
        frame: pd.DataFrame,
        operator_spec: dict[str, Any],
        target: pd.Series | None = None,
    ) -> float:
        operator = instantiate(operator_spec)
        operator.fit(frame, panel.feature_columns)
        transformed = operator.transform(frame, panel.feature_columns)
        context_scores: list[float] = []
        score_target = frame[panel.target_column] if target is None else target
        for _, subset in frame.groupby(panel.context_column, sort=True):
            features = transformed.loc[subset.index]
            target_values = score_target.loc[subset.index].to_numpy(dtype=float)
            if target_values.size < 2 or float(np.std(target_values)) <= 1e-12:
                context_scores.append(0.0)
                continue
            correlations: list[float] = []
            for column in features.columns:
                feature_values = features[column].to_numpy(dtype=float)
                if float(np.std(feature_values)) <= 1e-12:
                    continue
                correlation = float(np.corrcoef(feature_values, target_values)[0, 1])
                if np.isfinite(correlation):
                    correlations.append(abs(correlation))
            context_scores.append(max(correlations, default=0.0))
        return float(np.mean(context_scores)) if context_scores else 0.0

    def _operator_specs(
        self, panel: PanelData, proposal_frame: pd.DataFrame
    ) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        specs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        features = list(panel.feature_columns)

        def add_spec(representation: str, mutation: dict[str, Any]) -> None:
            action_operator = mutation
            action_representation = representation
            if self.augmentation_base_operator is not None:
                action_operator = {
                    "entrypoint": "tacit_agent.factors:FeatureUnionOperator",
                    "params": {
                        "operators": [self.augmentation_base_operator, mutation],
                        "prefix_outputs": True,
                    },
                }
                action_representation = f"{representation}_augmentation"
            specs.append((action_representation, action_operator, mutation))

        if "identity" in self.operator_families:
            add_spec(
                "identity",
                {
                    "entrypoint": "tacit_agent.factors:IdentityOperator",
                    "params": {"columns": features},
                },
            )
        if "interaction" in self.operator_families:
            pairs = [
                [left, right]
                for left_index, left in enumerate(features)
                for right in features[left_index + 1 :]
            ][: self.maximum_interactions]
            for left, right in pairs:
                add_spec(
                    "interaction",
                    {
                        "entrypoint": "tacit_agent.factors:InteractionOperator",
                        "params": {
                            "pairs": [[left, right]],
                            "include_original": self.include_original,
                        },
                    },
                )
        if "hinge" in self.operator_families:
            for feature in features:
                thresholds = sorted(
                    {
                        float(proposal_frame[feature].quantile(quantile))
                        for quantile in self.hinge_quantiles
                    }
                )
                add_spec(
                    "hinge",
                    {
                        "entrypoint": "tacit_agent.factors:HingeOperator",
                        "params": {
                            "feature": feature,
                            "thresholds": thresholds,
                            "include_original": self.include_original,
                        },
                    },
                )
        if "sine" in self.operator_families:
            for feature in features:
                add_spec(
                    "periodic",
                    {
                        "entrypoint": "tacit_agent.factors:SineOperator",
                        "params": {
                            "feature": feature,
                            "frequencies": self.sine_frequencies,
                            "include_original": self.include_original,
                        },
                    },
                )
        return specs

    def _proposal_residuals(
        self,
        panel: PanelData,
        proposal_frame: pd.DataFrame,
        base_actions: tuple[ActionDefinition, ...],
    ) -> pd.Series | None:
        if self.ranking != "residual_diagnostic":
            return None
        parent = next(
            (
                action
                for action in base_actions
                if action.action_id == self.residual_parent_action_id
            ),
            None,
        )
        if parent is None:
            raise ValueError(
                f"unknown residual parent action: {self.residual_parent_action_id}"
            )
        operator = instantiate(parent.operator)
        model = instantiate(parent.model)
        operator.fit(proposal_frame, panel.feature_columns)
        features = operator.transform(proposal_frame, panel.feature_columns)
        model.fit(features, proposal_frame[panel.target_column])
        predictions = model.predict(features)
        return pd.Series(
            proposal_frame[panel.target_column].to_numpy(dtype=float) - predictions,
            index=proposal_frame.index,
        )

    def generate(
        self,
        panel: PanelData,
        proposal_frame: pd.DataFrame,
        base_actions: tuple[ActionDefinition, ...],
    ) -> tuple[ExpertProposal, ...]:
        existing = {_action_signature(action) for action in base_actions}
        proposals: list[ExpertProposal] = []
        residuals = self._proposal_residuals(panel, proposal_frame, base_actions)
        scored_operators = [
            (
                representation,
                operator_spec,
                self._operator_score(
                    panel, proposal_frame, diagnostic_spec, target=residuals
                )
                if self.ranking in {"diagnostic", "residual_diagnostic"}
                else 0.0,
            )
            for representation, operator_spec, diagnostic_spec in self._operator_specs(
                panel, proposal_frame
            )
        ]
        for representation, operator_spec, proposal_score in scored_operators:
            for template in self.model_templates:
                if "model" not in template:
                    raise ValueError("each model template must contain a model spec")
                model_spec = template["model"]
                signature = _canonical_hash({"operator": operator_spec, "model": model_spec})
                if signature in existing:
                    continue
                action_id = f"discovered-{representation}-{signature[:10]}"
                model_family = str(template.get("model_family", "unspecified"))
                parents = (
                    (self.residual_parent_action_id,)
                    if self.residual_parent_action_id is not None
                    else tuple(
                        sorted(
                            action.action_id
                            for action in base_actions
                            if str(
                                action.metadata.get("model_family", "unspecified")
                            )
                            == model_family
                            or str(
                                action.metadata.get("representation", "unspecified")
                            )
                            == representation
                        )
                    )
                )
                if not parents:
                    parents = tuple(action.action_id for action in base_actions)
                action = ActionDefinition(
                    action_id=action_id,
                    operator=operator_spec,
                    model=model_spec,
                    metadata={
                        "representation": representation,
                        "model_family": model_family,
                        "origin": "training_only_discovery",
                        "parent_action_ids": list(parents),
                        "residual_parent_action_id": self.residual_parent_action_id,
                    },
                )
                proposals.append(
                    ExpertProposal(
                        action=action,
                        proposal_score=proposal_score,
                        parent_action_ids=parents,
                        proposal_reason=(
                            "proposal-window residual diagnostic"
                            if self.ranking == "residual_diagnostic"
                            else "proposal-window representation diagnostic"
                            if self.ranking == "diagnostic"
                            else "canonical finite grammar"
                        ),
                    )
                )
                existing.add(signature)
        proposals.sort(
            key=lambda proposal: (-proposal.proposal_score, proposal.action.action_id)
        )
        return tuple(proposals[: self.max_candidates])


@dataclass(slots=True)
class TrainingOnlyExpertDiscovery:
    """Retain generated experts using purged OOS evidence and BH-FDR control."""

    generator: dict[str, Any]
    n_splits: int = 3
    validation_periods: int = 12
    minimum_train_periods: int = 36
    label_delay_periods: int = 1
    reward_metric: str = "rank_ic"
    reward_quantile: float = 0.1
    minimum_effect: float = 0.0
    fdr_level: float = 0.1
    bootstrap_samples: int = 499
    bootstrap_block_length: int = 3
    max_retained: int = 6
    seed: int = 0
    comparison_mode: str = "best_base"

    def __post_init__(self) -> None:
        if self.n_splits <= 0 or self.validation_periods <= 0:
            raise ValueError("n_splits and validation_periods must be positive")
        if self.minimum_train_periods <= self.label_delay_periods:
            raise ValueError("minimum_train_periods must exceed label_delay_periods")
        if not 0 < self.fdr_level <= 1:
            raise ValueError("fdr_level must lie in (0, 1]")
        if self.bootstrap_samples <= 0 or self.bootstrap_block_length <= 0:
            raise ValueError("bootstrap settings must be positive")
        if self.max_retained <= 0:
            raise ValueError("max_retained must be positive")
        if self.comparison_mode not in {"best_base", "declared_parent"}:
            raise ValueError(
                "comparison_mode must be 'best_base' or 'declared_parent'"
            )

    def _folds(
        self, dates: list[pd.Timestamp]
    ) -> tuple[list[pd.Timestamp], list[tuple[list[pd.Timestamp], list[pd.Timestamp]]]]:
        required = self.minimum_train_periods + self.n_splits * self.validation_periods
        if len(dates) < required:
            raise ValueError(
                "training history is too short for expert discovery: "
                f"need {required} dates, received {len(dates)}"
            )
        first_validation = len(dates) - self.n_splits * self.validation_periods
        proposal_dates = dates[:first_validation]
        folds: list[tuple[list[pd.Timestamp], list[pd.Timestamp]]] = []
        for split_index in range(self.n_splits):
            start = first_validation + split_index * self.validation_periods
            fit_dates = dates[:start]
            if self.label_delay_periods:
                fit_dates = fit_dates[: -self.label_delay_periods]
            validation_dates = dates[start : start + self.validation_periods]
            folds.append((fit_dates, validation_dates))
        return proposal_dates, folds

    def _reward_series(
        self, panel: PanelData, frame: pd.DataFrame, predictions: np.ndarray
    ) -> pd.Series:
        if self.reward_metric == "rank_ic":
            return rank_ic_by_date(
                frame, predictions, panel.date_column, panel.target_column
            )
        if self.reward_metric == "top_quantile_long_only":
            return top_quantile_long_only_rewards(
                frame,
                predictions,
                panel.date_column,
                panel.target_column,
                self.reward_quantile,
            )
        raise ValueError(f"unsupported discovery reward metric: {self.reward_metric}")

    def _evaluate_actions(
        self,
        panel: PanelData,
        train: pd.DataFrame,
        actions: tuple[ActionDefinition, ...],
        folds: list[tuple[list[pd.Timestamp], list[pd.Timestamp]]],
        fit_scope: str,
    ) -> dict[tuple[str, str], list[float]]:
        if fit_scope not in {"global", "per_context"}:
            raise ValueError("fit_scope must be 'global' or 'per_context'")
        contexts = sorted(train[panel.context_column].astype(str).unique())
        evidence = {
            (context_id, action.action_id): []
            for context_id in contexts
            for action in actions
        }
        for fit_dates, validation_dates in folds:
            fit_frame = train[train[panel.date_column].isin(fit_dates)]
            validation_frame = train[train[panel.date_column].isin(validation_dates)]
            if fit_scope == "global":
                for action in actions:
                    operator = instantiate(_replace_seed_marker(action.operator, self.seed))
                    model = instantiate(_replace_seed_marker(action.model, self.seed))
                    operator.fit(fit_frame, panel.feature_columns)
                    fit_features = operator.transform(fit_frame, panel.feature_columns)
                    validation_features = operator.transform(
                        validation_frame, panel.feature_columns
                    )
                    model.fit(fit_features, fit_frame[panel.target_column])
                    predictions = pd.Series(
                        model.predict(validation_features), index=validation_frame.index
                    )
                    for context_id in contexts:
                        context_validation = validation_frame[
                            validation_frame[panel.context_column].astype(str)
                            == context_id
                        ]
                        if context_validation.empty:
                            continue
                        rewards = self._reward_series(
                            panel,
                            context_validation,
                            predictions.loc[context_validation.index].to_numpy(),
                        )
                        evidence[(context_id, action.action_id)].extend(
                            float(value) for value in rewards.to_numpy()
                        )
                continue
            for context_id in contexts:
                context_fit = fit_frame[
                    fit_frame[panel.context_column].astype(str) == context_id
                ]
                context_validation = validation_frame[
                    validation_frame[panel.context_column].astype(str) == context_id
                ]
                if context_fit.empty or context_validation.empty:
                    continue
                for action in actions:
                    operator = instantiate(_replace_seed_marker(action.operator, self.seed))
                    model = instantiate(_replace_seed_marker(action.model, self.seed))
                    operator.fit(context_fit, panel.feature_columns)
                    fit_features = operator.transform(context_fit, panel.feature_columns)
                    validation_features = operator.transform(
                        context_validation, panel.feature_columns
                    )
                    model.fit(fit_features, context_fit[panel.target_column])
                    predictions = model.predict(validation_features)
                    rewards = self._reward_series(panel, context_validation, predictions)
                    evidence[(context_id, action.action_id)].extend(
                        float(value) for value in rewards.to_numpy()
                    )
        return evidence

    def _bootstrap_p_value(self, differences: np.ndarray, seed_offset: int) -> float:
        values = np.asarray(differences, dtype=float)
        values = values[np.isfinite(values)]
        if values.size < 2 or float(values.mean()) <= 0:
            return 1.0
        centered = values - values.mean()
        block = min(self.bootstrap_block_length, values.size)
        rng = np.random.default_rng(self.seed + seed_offset)
        exceedances = 0
        observed = float(values.mean())
        for _ in range(self.bootstrap_samples):
            sampled: list[float] = []
            while len(sampled) < values.size:
                start = int(rng.integers(0, values.size))
                sampled.extend(
                    centered[(start + offset) % values.size] for offset in range(block)
                )
            if float(np.mean(sampled[: values.size])) >= observed:
                exceedances += 1
        return (exceedances + 1.0) / (self.bootstrap_samples + 1.0)

    @staticmethod
    def _bh_adjust(p_values: list[float]) -> list[float]:
        if not p_values:
            return []
        order = np.argsort(np.asarray(p_values, dtype=float))
        adjusted = np.ones(len(p_values), dtype=float)
        running = 1.0
        for reverse_rank, index in enumerate(order[::-1], start=1):
            rank = len(p_values) - reverse_rank + 1
            value = min(running, p_values[int(index)] * len(p_values) / rank)
            running = value
            adjusted[int(index)] = value
        return adjusted.tolist()

    def discover(
        self,
        panel: PanelData,
        train: pd.DataFrame,
        base_actions: tuple[ActionDefinition, ...],
        fit_scope: str = "per_context",
    ) -> ExpertDiscoveryResult:
        dates = list(sorted(train[panel.date_column].unique()))
        proposal_dates, folds = self._folds(dates)
        proposal_frame = train[train[panel.date_column].isin(proposal_dates)]
        generator = instantiate(_replace_seed_marker(self.generator, self.seed))
        proposals = generator.generate(panel, proposal_frame, base_actions)
        if not proposals:
            return ExpertDiscoveryResult((), (), len(proposal_dates), 0)
        candidate_actions = tuple(proposal.action for proposal in proposals)
        evidence = self._evaluate_actions(
            panel, train, base_actions + candidate_actions, folds, fit_scope
        )
        contexts = sorted(train[panel.context_column].astype(str).unique())
        hypotheses: list[dict[str, Any]] = []
        base_action_by_id = {action.action_id: action for action in base_actions}
        for proposal_index, proposal in enumerate(proposals):
            for context_index, context_id in enumerate(contexts):
                comparator_actions = base_actions
                if self.comparison_mode == "declared_parent":
                    comparator_actions = tuple(
                        base_action_by_id[parent_id]
                        for parent_id in proposal.parent_action_ids
                        if parent_id in base_action_by_id
                    )
                    if not comparator_actions:
                        raise ValueError(
                            "declared-parent comparison requires a valid base parent"
                        )
                incumbent = max(
                    comparator_actions,
                    key=lambda action: np.mean(
                        evidence[(context_id, action.action_id)] or [0.0]
                    ),
                )
                candidate_values = np.asarray(
                    evidence[(context_id, proposal.action.action_id)], dtype=float
                )
                incumbent_values = np.asarray(
                    evidence[(context_id, incumbent.action_id)], dtype=float
                )
                size = min(candidate_values.size, incumbent_values.size)
                if size == 0:
                    continue
                differences = candidate_values[:size] - incumbent_values[:size]
                effect = float(differences.mean()) if size else 0.0
                hypotheses.append(
                    {
                        "action_id": proposal.action.action_id,
                        "context_id": context_id,
                        "incumbent_action_id": incumbent.action_id,
                        "effect": effect,
                        "raw_p_value": self._bootstrap_p_value(
                            differences,
                            proposal_index * max(1, len(contexts)) + context_index,
                        ),
                        "observations": int(size),
                        "comparison_mode": self.comparison_mode,
                    }
                )
        adjusted = self._bh_adjust(
            [float(hypothesis["raw_p_value"]) for hypothesis in hypotheses]
        )
        for hypothesis, adjusted_p_value in zip(hypotheses, adjusted):
            hypothesis["adjusted_p_value"] = adjusted_p_value

        proposal_by_id = {proposal.action.action_id: proposal for proposal in proposals}
        records: list[dict[str, Any]] = []
        eligible: list[tuple[float, float, ExpertProposal]] = []
        for action_id, proposal in proposal_by_id.items():
            tests = [
                hypothesis
                for hypothesis in hypotheses
                if hypothesis["action_id"] == action_id
            ]
            supporting = [
                hypothesis
                for hypothesis in tests
                if float(hypothesis["effect"]) >= self.minimum_effect
                and float(hypothesis["adjusted_p_value"]) <= self.fdr_level
            ]
            best_effect = max(
                (float(hypothesis["effect"]) for hypothesis in tests), default=0.0
            )
            best_adjusted = min(
                (float(hypothesis["adjusted_p_value"]) for hypothesis in tests),
                default=1.0,
            )
            if supporting:
                eligible.append((best_effect, -best_adjusted, proposal))
            records.append(
                {
                    "action_id": action_id,
                    "operator": proposal.action.operator,
                    "model": proposal.action.model,
                    "metadata": proposal.action.metadata,
                    "status": "eligible" if supporting else "rejected",
                    "proposal_score": proposal.proposal_score,
                    "proposal_reason": proposal.proposal_reason,
                    "parent_action_ids": list(proposal.parent_action_ids),
                    "supporting_contexts": [
                        hypothesis["context_id"] for hypothesis in supporting
                    ],
                    "untested_contexts": sorted(
                        set(contexts).difference(
                            hypothesis["context_id"] for hypothesis in tests
                        )
                    ),
                    "tests": tests,
                }
            )

        eligible.sort(key=lambda item: (-item[0], -item[1], item[2].action.action_id))
        retained_ids = {
            proposal.action.action_id
            for _, _, proposal in eligible[: self.max_retained]
        }
        for record in records:
            if record["action_id"] in retained_ids:
                record["status"] = "retained"
            elif record["status"] == "eligible":
                record["status"] = "capacity_rejected"
        retained_actions = tuple(
            proposal.action
            for proposal in proposals
            if proposal.action.action_id in retained_ids
        )
        return ExpertDiscoveryResult(
            retained_actions=retained_actions,
            records=tuple(records),
            proposal_dates=len(proposal_dates),
            validation_dates=sum(len(validation) for _, validation in folds),
        )

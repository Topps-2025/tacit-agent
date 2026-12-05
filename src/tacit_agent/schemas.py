"""Typed, serializable contracts for research-policy experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def _require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_probability(value: float, field_name: str) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{field_name} must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class ResearchContext:
    """Observable conditions available before a research action is selected."""

    context_id: str
    factor_group: str
    horizon: str
    representation: str
    market_regime: str = "unspecified"
    data_signature: dict[str, float | int | str] = field(default_factory=dict)
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("context_id", "factor_group", "horizon", "representation"):
            _require_text(getattr(self, name), name)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ResearchAction:
    """A validated operation that can be executed by the experiment harness."""

    action_id: str
    model_family: str
    operator: str
    representation_update: str | None = None
    hyperparameters: dict[str, float | int | str | bool] = field(default_factory=dict)
    estimated_cost: float = 1.0

    def __post_init__(self) -> None:
        _require_text(self.action_id, "action_id")
        _require_text(self.model_family, "model_family")
        _require_text(self.operator, "operator")
        if self.estimated_cost <= 0:
            raise ValueError("estimated_cost must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ExperimentRecord:
    """An append-only observation produced by executing one research action."""

    experiment_id: str
    context: ResearchContext
    action: ResearchAction
    metrics: dict[str, float]
    reward: float
    split_id: str
    seed: int
    code_revision: str
    artifact_uri: str | None = None
    failure: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        _require_text(self.experiment_id, "experiment_id")
        _require_text(self.split_id, "split_id")
        _require_text(self.code_revision, "code_revision")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if not self.metrics and self.failure is None:
            raise ValueError("successful experiments must record at least one metric")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TacitRule:
    """A testable context-action preference inferred from experimental contrasts."""

    rule_id: str
    context_predicate: dict[str, float | int | str | bool]
    preferred_action: str
    avoided_action: str | None
    expected_advantage: float
    confidence: float
    support_experiments: tuple[str, ...]
    invalidation_condition: str
    status: str = "candidate"

    def __post_init__(self) -> None:
        _require_text(self.rule_id, "rule_id")
        _require_text(self.preferred_action, "preferred_action")
        _require_text(self.invalidation_condition, "invalidation_condition")
        _require_probability(self.confidence, "confidence")
        if not self.context_predicate:
            raise ValueError("context_predicate must not be empty")
        if not self.support_experiments:
            raise ValueError("support_experiments must not be empty")
        if self.status not in {"candidate", "validated", "rejected", "retired"}:
            raise ValueError("unsupported rule status")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

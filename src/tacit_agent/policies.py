"""Budgeted research policies over a shared action catalog."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def _argmax_with_random_tie(
    values: dict[str, float], rng: np.random.Generator
) -> str:
    maximum = max(values.values())
    candidates = sorted(key for key, value in values.items() if np.isclose(value, maximum))
    return str(rng.choice(candidates))


def _recommendation_from_scores(
    scores: dict[str, float],
    rng: np.random.Generator,
    ensemble_size: int,
    temperature: float,
) -> str | dict[str, float]:
    if ensemble_size <= 1:
        return _argmax_with_random_tie(scores, rng)
    if temperature <= 0:
        raise ValueError("ensemble temperature must be positive")
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    selected = ordered[: min(ensemble_size, len(ordered))]
    values = np.asarray([scores[key] for key in selected], dtype=float)
    logits = (values - values.max()) / temperature
    weights = np.exp(np.clip(logits, -50.0, 50.0))
    weights = weights / weights.sum()
    return {key: float(weight) for key, weight in zip(selected, weights)}


@dataclass(slots=True)
class RandomPolicy:
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)
    _actions: tuple[str, ...] = field(default=(), init=False, repr=False)
    _recommendations: dict[str, str] = field(default_factory=dict, init=False, repr=False)

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._actions = action_ids
        self._recommendations = {
            context_id: str(self._rng.choice(action_ids)) for context_id in context_ids
        }

    def select(self, context_id: str) -> str:
        return str(self._rng.choice(self._actions))

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        return None

    def recommend(self, context_ids: tuple[str, ...]) -> dict[str, str]:
        return dict(self._recommendations)


@dataclass(slots=True)
class GlobalUCBPolicy:
    """A strong context-free baseline constrained to one final action."""

    exploration: float = 1.0
    ensemble_size: int = 1
    ensemble_temperature: float = 0.05
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)
    _counts: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _sums: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _steps: int = field(default=0, init=False, repr=False)

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._counts = {action_id: 0 for action_id in action_ids}
        self._sums = {action_id: 0.0 for action_id in action_ids}
        self._steps = 0

    def select(self, context_id: str) -> str:
        unobserved = [key for key, count in self._counts.items() if count == 0]
        if unobserved:
            return str(self._rng.choice(sorted(unobserved)))
        scores = {
            action_id: self._sums[action_id] / count
            + self.exploration * math.sqrt(math.log(max(self._steps, 2)) / count)
            for action_id, count in self._counts.items()
        }
        return _argmax_with_random_tie(scores, self._rng)

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        self._steps += 1
        self._counts[action_id] += 1
        self._sums[action_id] += reward

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        means = {
            action_id: self._sums[action_id] / max(self._counts[action_id], 1)
            for action_id in self._counts
        }
        selected = _recommendation_from_scores(
            means, self._rng, self.ensemble_size, self.ensemble_temperature
        )
        return {
            context_id: dict(selected) if isinstance(selected, dict) else selected
            for context_id in context_ids
        }


@dataclass(slots=True)
class ContextualUCBPolicy:
    """Independent UCB posteriors for observable research contexts."""

    exploration: float = 0.6
    ensemble_size: int = 1
    ensemble_temperature: float = 0.05
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)
    _actions: tuple[str, ...] = field(default=(), init=False, repr=False)
    _counts: dict[str, dict[str, int]] = field(default_factory=dict, init=False, repr=False)
    _sums: dict[str, dict[str, float]] = field(default_factory=dict, init=False, repr=False)
    _steps: dict[str, int] = field(default_factory=dict, init=False, repr=False)

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._actions = action_ids
        self._counts = {
            context_id: {action_id: 0 for action_id in action_ids}
            for context_id in context_ids
        }
        self._sums = {
            context_id: {action_id: 0.0 for action_id in action_ids}
            for context_id in context_ids
        }
        self._steps = {context_id: 0 for context_id in context_ids}

    def select(self, context_id: str) -> str:
        counts = self._counts[context_id]
        unobserved = [key for key, count in counts.items() if count == 0]
        if unobserved:
            return str(self._rng.choice(sorted(unobserved)))
        scores = {
            action_id: self._sums[context_id][action_id] / count
            + self.exploration
            * math.sqrt(math.log(max(self._steps[context_id], 2)) / count)
            for action_id, count in counts.items()
        }
        return _argmax_with_random_tie(scores, self._rng)

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        self._steps[context_id] += 1
        self._counts[context_id][action_id] += 1
        self._sums[context_id][action_id] += reward

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        selections: dict[str, str | dict[str, float]] = {}
        for context_id in context_ids:
            means = {
                action_id: self._sums[context_id][action_id] / max(count, 1)
                for action_id, count in self._counts[context_id].items()
            }
            selections[context_id] = _recommendation_from_scores(
                means, self._rng, self.ensemble_size, self.ensemble_temperature
            )
        return selections


@dataclass(slots=True)
class ContextualThompsonPolicy:
    """Independent Gaussian Thompson sampling for each context-action pair."""

    prior_precision: float = 1.0
    observation_precision: float = 25.0
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)
    _counts: dict[str, dict[str, int]] = field(default_factory=dict, init=False)
    _sums: dict[str, dict[str, float]] = field(default_factory=dict, init=False)

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._counts = {
            context_id: {action_id: 0 for action_id in action_ids}
            for context_id in context_ids
        }
        self._sums = {
            context_id: {action_id: 0.0 for action_id in action_ids}
            for context_id in context_ids
        }

    def _posterior(self, context_id: str, action_id: str) -> tuple[float, float]:
        count = self._counts[context_id][action_id]
        precision = self.prior_precision + self.observation_precision * count
        mean_value = (
            self.observation_precision * self._sums[context_id][action_id] / precision
        )
        return mean_value, 1.0 / np.sqrt(precision)

    def select(self, context_id: str) -> str:
        samples = {
            action_id: float(self._rng.normal(*self._posterior(context_id, action_id)))
            for action_id in self._counts[context_id]
        }
        return _argmax_with_random_tie(samples, self._rng)

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        self._counts[context_id][action_id] += 1
        self._sums[context_id][action_id] += reward

    def recommend(self, context_ids: tuple[str, ...]) -> dict[str, str]:
        selections: dict[str, str] = {}
        for context_id in context_ids:
            means = {
                action_id: self._posterior(context_id, action_id)[0]
                for action_id in self._counts[context_id]
            }
            selections[context_id] = _argmax_with_random_tie(means, self._rng)
        return selections


@dataclass(slots=True)
class GraphSharedLinUCBPolicy:
    """Share evidence through graph-derived context-action compatibility features."""

    exploration: float = 0.25
    ridge: float = 1.0
    ensemble_size: int = 1
    ensemble_temperature: float = 0.05
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)
    _context_features: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _action_features: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _context_keys: tuple[str, ...] = field(default=(), init=False)
    _action_keys: tuple[str, ...] = field(default=(), init=False)
    _actions: tuple[str, ...] = field(default=(), init=False)
    _matrix: np.ndarray | None = field(default=None, init=False, repr=False)
    _inverse: np.ndarray | None = field(default=None, init=False, repr=False)
    _vector: np.ndarray | None = field(default=None, init=False, repr=False)

    def configure(
        self,
        context_features: dict[str, dict[str, float]],
        action_features: dict[str, dict[str, float]],
    ) -> None:
        self._context_features = context_features
        self._action_features = action_features
        self._context_keys = tuple(
            sorted({key for values in context_features.values() for key in values})
        )
        self._action_keys = tuple(
            sorted({key for values in action_features.values() for key in values})
        )

    def _features(self, context_id: str, action_id: str) -> np.ndarray:
        context = np.asarray(
            [self._context_features[context_id].get(key, 0.0) for key in self._context_keys]
        )
        action = np.asarray(
            [self._action_features[action_id].get(key, 0.0) for key in self._action_keys]
        )
        interaction = np.outer(context, action).ravel()
        return np.concatenate(([1.0], context, action, interaction))

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        if not self._context_features or not self._action_features:
            raise RuntimeError("graph-shared policy requires configured descriptors")
        self._rng = np.random.default_rng(self.seed)
        self._actions = action_ids
        dimension = len(self._features(context_ids[0], action_ids[0]))
        self._matrix = np.eye(dimension) * self.ridge
        self._inverse = np.eye(dimension) / self.ridge
        self._vector = np.zeros(dimension)

    def _parameters(self) -> tuple[np.ndarray, np.ndarray]:
        if self._inverse is None or self._vector is None:
            raise RuntimeError("policy has not been reset")
        return self._inverse @ self._vector, self._inverse

    def select(self, context_id: str) -> str:
        parameters, inverse = self._parameters()
        scores: dict[str, float] = {}
        for action_id in self._actions:
            features = self._features(context_id, action_id)
            uncertainty = float(np.sqrt(features @ inverse @ features))
            scores[action_id] = float(parameters @ features) + self.exploration * uncertainty
        return _argmax_with_random_tie(scores, self._rng)

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        if self._matrix is None or self._inverse is None or self._vector is None:
            raise RuntimeError("policy has not been reset")
        features = self._features(context_id, action_id)
        projected = self._inverse @ features
        denominator = 1.0 + float(features @ projected)
        self._inverse -= np.outer(projected, projected) / denominator
        self._matrix += np.outer(features, features)
        self._vector += reward * features

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        parameters, _ = self._parameters()
        selections: dict[str, str | dict[str, float]] = {}
        for context_id in context_ids:
            scores = {
                action_id: float(parameters @ self._features(context_id, action_id))
                for action_id in self._actions
            }
            selections[context_id] = _recommendation_from_scores(
                scores, self._rng, self.ensemble_size, self.ensemble_temperature
            )
        return selections


@dataclass(slots=True)
class GraphTacitPriorUCBPolicy:
    """Use graph-key alignment as a falsifiable prior, then update from feedback."""

    prior_strength: float = 5.0
    exploration: float = 0.05
    direct_weight: float = 1.0
    abstraction_weight: float = 1.0
    ensemble_size: int = 1
    ensemble_temperature: float = 0.05
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)
    _context_features: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _action_features: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _counts: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _sums: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _steps: dict[str, int] = field(default_factory=dict, init=False)

    def configure(
        self,
        context_features: dict[str, dict[str, float]],
        action_features: dict[str, dict[str, float]],
    ) -> None:
        self._context_features = context_features
        self._action_features = action_features

    def _compatibility(self, context_id: str, action_id: str) -> float:
        context = self._context_features[context_id]
        action = self._action_features[action_id]
        active = [key for key, value in action.items() if value > 0 and key in context]
        if not active:
            return 0.0
        direct_key = f"action_prior::{action_id}"
        direct = context.get(direct_key, 0.0) * action.get(direct_key, 0.0)
        abstractions = [
            context[key] * action[key] for key in active if key != direct_key
        ]
        if direct_key not in active:
            return float(np.mean(abstractions)) if abstractions else 0.0
        abstraction = float(np.mean(abstractions)) if abstractions else direct
        total_weight = self.direct_weight + self.abstraction_weight
        if total_weight <= 0:
            raise ValueError("tacit prior weights must have a positive sum")
        return float(
            (self.direct_weight * direct + self.abstraction_weight * abstraction)
            / total_weight
        )

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        if not self._context_features or not self._action_features:
            raise RuntimeError("graph-tacit policy requires configured descriptors")
        if self.prior_strength <= 0:
            raise ValueError("prior_strength must be positive")
        self._rng = np.random.default_rng(self.seed)
        self._counts = {
            context_id: {action_id: self.prior_strength for action_id in action_ids}
            for context_id in context_ids
        }
        self._sums = {
            context_id: {
                action_id: self.prior_strength
                * self._compatibility(context_id, action_id)
                for action_id in action_ids
            }
            for context_id in context_ids
        }
        self._steps = {context_id: 0 for context_id in context_ids}

    def select(self, context_id: str) -> str:
        scores = {
            action_id: self._sums[context_id][action_id] / count
            + self.exploration
            * math.sqrt(
                math.log(max(self._steps[context_id] + 2, 2)) / count
            )
            for action_id, count in self._counts[context_id].items()
        }
        return _argmax_with_random_tie(scores, self._rng)

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        self._steps[context_id] += 1
        self._counts[context_id][action_id] += 1.0
        self._sums[context_id][action_id] += reward

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        selections: dict[str, str | dict[str, float]] = {}
        for context_id in context_ids:
            means = {
                action_id: self._sums[context_id][action_id] / count
                for action_id, count in self._counts[context_id].items()
            }
            selections[context_id] = _recommendation_from_scores(
                means, self._rng, self.ensemble_size, self.ensemble_temperature
            )
        return selections


@dataclass(slots=True)
class DirectEvidencePriorUCBPolicy(GraphTacitPriorUCBPolicy):
    """Strong warm-start baseline using direct OOS action evidence only."""

    def _compatibility(self, context_id: str, action_id: str) -> float:
        key = f"action_prior::{action_id}"
        return float(
            self._context_features[context_id].get(key, 0.0)
            * self._action_features[action_id].get(key, 0.0)
        )


@dataclass(slots=True)
class HierarchicalGraphTacitUCBPolicy(GraphTacitPriorUCBPolicy):
    """Shrink sparse contextual evidence toward a graph-informed global posterior."""

    pooling_strength: float = 6.0
    _global_counts: dict[str, float] = field(default_factory=dict, init=False)
    _global_sums: dict[str, float] = field(default_factory=dict, init=False)
    _local_observations: dict[str, dict[str, int]] = field(
        default_factory=dict, init=False
    )

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        GraphTacitPriorUCBPolicy.reset(self, context_ids, action_ids)
        if self.pooling_strength < 0:
            raise ValueError("pooling_strength must be non-negative")
        self._global_counts = {
            action_id: self.prior_strength for action_id in action_ids
        }
        self._global_sums = {
            action_id: self.prior_strength
            * float(
                np.mean(
                    [
                        self._compatibility(context_id, action_id)
                        for context_id in context_ids
                    ]
                )
            )
            for action_id in action_ids
        }
        self._local_observations = {
            context_id: {action_id: 0 for action_id in action_ids}
            for context_id in context_ids
        }

    def _pooled_mean(self, context_id: str, action_id: str) -> float:
        local_mean = (
            self._sums[context_id][action_id] / self._counts[context_id][action_id]
        )
        global_mean = self._global_sums[action_id] / self._global_counts[action_id]
        observations = self._local_observations[context_id][action_id]
        local_weight = observations / (observations + self.pooling_strength)
        return float(local_weight * local_mean + (1.0 - local_weight) * global_mean)

    def select(self, context_id: str) -> str:
        scores = {
            action_id: self._pooled_mean(context_id, action_id)
            + self.exploration
            * math.sqrt(
                math.log(max(self._steps[context_id] + 2, 2))
                / (self._global_counts[action_id] + self._counts[context_id][action_id])
            )
            for action_id in self._counts[context_id]
        }
        return _argmax_with_random_tie(scores, self._rng)

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        GraphTacitPriorUCBPolicy.update(self, context_id, action_id, reward)
        self._global_counts[action_id] += 1.0
        self._global_sums[action_id] += reward
        self._local_observations[context_id][action_id] += 1

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        return {
            context_id: _recommendation_from_scores(
                {
                    action_id: self._pooled_mean(context_id, action_id)
                    for action_id in self._counts[context_id]
                },
                self._rng,
                self.ensemble_size,
                self.ensemble_temperature,
            )
            for context_id in context_ids
        }


@dataclass(slots=True)
class DiscountedContextualHedgePolicy:
    """Full-information expert baseline with recency-weighted utilities."""

    discount: float = 0.94
    ensemble_size: int = 3
    ensemble_temperature: float = 0.01
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)
    _scores: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _observations: dict[str, dict[str, int]] = field(default_factory=dict, init=False)

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        if not 0 <= self.discount < 1:
            raise ValueError("discount must be in [0, 1)")
        self._rng = np.random.default_rng(self.seed)
        self._scores = {
            context_id: {action_id: 0.0 for action_id in action_ids}
            for context_id in context_ids
        }
        self._observations = {
            context_id: {action_id: 0 for action_id in action_ids}
            for context_id in context_ids
        }

    def select(self, context_id: str) -> str:
        unobserved = [
            action_id
            for action_id, count in self._observations[context_id].items()
            if count == 0
        ]
        if unobserved:
            return str(self._rng.choice(sorted(unobserved)))
        return _argmax_with_random_tie(self._scores[context_id], self._rng)

    def _update_score(self, context_id: str, action_id: str, reward: float) -> None:
        count = self._observations[context_id][action_id]
        if count == 0:
            self._scores[context_id][action_id] = float(reward)
        else:
            self._scores[context_id][action_id] = float(
                self.discount * self._scores[context_id][action_id]
                + (1.0 - self.discount) * reward
            )
        self._observations[context_id][action_id] = count + 1

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        self._update_score(context_id, action_id, reward)

    def observe_full_information(
        self, context_id: str, rewards: dict[str, float]
    ) -> None:
        if set(rewards) != set(self._scores[context_id]):
            raise ValueError("full-information rewards must cover every action")
        for action_id, reward in rewards.items():
            self._update_score(context_id, action_id, reward)

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        return {
            context_id: _recommendation_from_scores(
                self._scores[context_id],
                self._rng,
                self.ensemble_size,
                self.ensemble_temperature,
            )
            for context_id in context_ids
        }


@dataclass(slots=True)
class GraphTacitAdaptiveHedgePolicy(DiscountedContextualHedgePolicy):
    """Discounted expert learning with decaying graph priors and group transfer."""

    prior_weight: float = 0.25
    transfer_weight: float = 0.25
    direct_weight: float = 1.0
    abstraction_weight: float = 1.0
    _context_features: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _action_features: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _group_scores: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _rounds: dict[str, int] = field(default_factory=dict, init=False)

    def configure(
        self,
        context_features: dict[str, dict[str, float]],
        action_features: dict[str, dict[str, float]],
    ) -> None:
        self._context_features = context_features
        self._action_features = action_features

    def _group_keys(self, action_id: str) -> tuple[str, ...]:
        return tuple(
            sorted(
                key
                for key, value in self._action_features[action_id].items()
                if value > 0 and not key.startswith("action_prior::")
            )
        )

    def _compatibility(self, context_id: str, action_id: str) -> float:
        context = self._context_features[context_id]
        direct_key = f"action_prior::{action_id}"
        direct = float(context.get(direct_key, 0.0))
        abstractions = [
            float(context.get(key, 0.0)) for key in self._group_keys(action_id)
        ]
        abstraction = float(np.mean(abstractions)) if abstractions else direct
        total_weight = self.direct_weight + self.abstraction_weight
        if total_weight <= 0:
            raise ValueError("tacit prior weights must have a positive sum")
        return float(
            (self.direct_weight * direct + self.abstraction_weight * abstraction)
            / total_weight
        )

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        if not self._context_features or not self._action_features:
            raise RuntimeError("graph-tacit policy requires configured descriptors")
        if self.prior_weight < 0 or self.transfer_weight < 0:
            raise ValueError("graph weights must be non-negative")
        DiscountedContextualHedgePolicy.reset(self, context_ids, action_ids)
        group_keys = sorted(
            {key for action_id in action_ids for key in self._group_keys(action_id)}
        )
        self._group_scores = {
            context_id: {key: 0.0 for key in group_keys}
            for context_id in context_ids
        }
        self._rounds = {context_id: 0 for context_id in context_ids}

    def _combined_scores(self, context_id: str) -> dict[str, float]:
        prior_scale = self.prior_weight / math.sqrt(self._rounds[context_id] + 1.0)
        scores: dict[str, float] = {}
        for action_id, direct_score in self._scores[context_id].items():
            groups = self._group_keys(action_id)
            transfer = (
                float(np.mean([self._group_scores[context_id][key] for key in groups]))
                if groups
                else 0.0
            )
            scores[action_id] = float(
                direct_score
                + prior_scale * self._compatibility(context_id, action_id)
                + self.transfer_weight * transfer
            )
        return scores

    def select(self, context_id: str) -> str:
        unobserved = [
            action_id
            for action_id, count in self._observations[context_id].items()
            if count == 0
        ]
        if unobserved:
            return str(self._rng.choice(sorted(unobserved)))
        return _argmax_with_random_tie(self._combined_scores(context_id), self._rng)

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        DiscountedContextualHedgePolicy.update(self, context_id, action_id, reward)
        for key in self._group_keys(action_id):
            self._group_scores[context_id][key] = float(
                self.discount * self._group_scores[context_id][key]
                + (1.0 - self.discount) * reward
            )
        self._rounds[context_id] += 1

    def observe_full_information(
        self, context_id: str, rewards: dict[str, float]
    ) -> None:
        DiscountedContextualHedgePolicy.observe_full_information(
            self, context_id, rewards
        )
        grouped: dict[str, list[float]] = {}
        for action_id, reward in rewards.items():
            for key in self._group_keys(action_id):
                grouped.setdefault(key, []).append(float(reward))
        for key, values in grouped.items():
            group_reward = float(np.mean(values))
            self._group_scores[context_id][key] = float(
                self.discount * self._group_scores[context_id][key]
                + (1.0 - self.discount) * group_reward
            )
        self._rounds[context_id] += 1

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        return {
            context_id: _recommendation_from_scores(
                self._combined_scores(context_id),
                self._rng,
                self.ensemble_size,
                self.ensemble_temperature,
            )
            for context_id in context_ids
        }

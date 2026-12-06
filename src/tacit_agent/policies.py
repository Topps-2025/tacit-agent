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
class GraphNeighborUCBPolicy(ContextualUCBPolicy):
    """Propagate selected-action rewards to typed graph neighbors as soft evidence."""

    transfer_rate: float = 0.15
    minimum_similarity: float = 0.25
    group_prefixes: tuple[str, ...] = (
        "representation",
        "model_family",
        "signal_direction",
        "interaction",
    )
    _action_features: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _similarities: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )

    def configure(
        self,
        context_features: dict[str, dict[str, float]],
        action_features: dict[str, dict[str, float]],
    ) -> None:
        self._action_features = action_features

    def _active_groups(self, action_id: str) -> set[str]:
        prefixes = tuple(f"{value}::" for value in self.group_prefixes)
        return {
            key
            for key, value in self._action_features[action_id].items()
            if value > 0 and key.startswith(prefixes)
        }

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        if not self._action_features:
            raise RuntimeError("graph-neighbor policy requires action descriptors")
        if not 0 <= self.transfer_rate <= 1:
            raise ValueError("transfer_rate must be in [0, 1]")
        if not 0 <= self.minimum_similarity <= 1:
            raise ValueError("minimum_similarity must be in [0, 1]")
        ContextualUCBPolicy.reset(self, context_ids, action_ids)
        groups = {action_id: self._active_groups(action_id) for action_id in action_ids}
        self._similarities = {action_id: {} for action_id in action_ids}
        for source in action_ids:
            for target in action_ids:
                if source == target:
                    similarity = 1.0
                else:
                    denominator = math.sqrt(len(groups[source]) * len(groups[target]))
                    similarity = (
                        len(groups[source] & groups[target]) / denominator
                        if denominator > 0
                        else 0.0
                    )
                self._similarities[source][target] = float(similarity)

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        self._steps[context_id] += 1
        for target_id, similarity in self._similarities[action_id].items():
            if target_id == action_id:
                weight = 1.0
            elif similarity >= self.minimum_similarity:
                weight = self.transfer_rate * similarity
            else:
                continue
            self._counts[context_id][target_id] += weight
            self._sums[context_id][target_id] += weight * reward

    def audit_state(self) -> dict[str, object]:
        edges = sum(
            1
            for source, targets in self._similarities.items()
            for target, value in targets.items()
            if source != target and value >= self.minimum_similarity
        )
        return {
            "transfer_rate": self.transfer_rate,
            "minimum_similarity": self.minimum_similarity,
            "directed_transfer_edges": edges,
            "group_prefixes": list(self.group_prefixes),
        }


@dataclass(slots=True)
class GeneratedBranchGuardHedge:
    """Open or close generated branches from delayed, context-level evidence."""

    discount: float = 0.9
    ensemble_size: int = 9
    ensemble_temperature: float = 0.005
    seed: int = 0
    minimum_advantage: float = 0.0
    generated_action_prefix: str = "graph-"
    adapt_online: bool = True
    open_from_validation: bool = True
    one_way_activation: bool = False
    minimum_online_observations: int = 0
    confidence_z: float = 0.0
    _rng: np.random.Generator = field(init=False, repr=False)
    _scores: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _observations: dict[str, dict[str, int]] = field(
        default_factory=dict, init=False
    )
    _all_actions: tuple[str, ...] = field(default=(), init=False)
    _base_actions: tuple[str, ...] = field(default=(), init=False)
    _generated_actions: tuple[str, ...] = field(default=(), init=False)
    _allowed_actions: dict[str, tuple[str, ...]] = field(
        default_factory=dict, init=False
    )
    _advantages: dict[str, float] = field(default_factory=dict, init=False)
    _online_differences: dict[str, list[float]] = field(
        default_factory=dict, init=False
    )
    _phase: str = field(default="validation", init=False)

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        if self.minimum_advantage < 0:
            raise ValueError("minimum_advantage must be non-negative")
        if not 0 <= self.discount < 1:
            raise ValueError("discount must be in [0, 1)")
        if self.minimum_online_observations < 0 or self.confidence_z < 0:
            raise ValueError("online evidence parameters must be non-negative")
        self._rng = np.random.default_rng(self.seed)
        self._scores = {
            context_id: {action_id: 0.0 for action_id in action_ids}
            for context_id in context_ids
        }
        self._observations = {
            context_id: {action_id: 0 for action_id in action_ids}
            for context_id in context_ids
        }
        self._all_actions = action_ids
        self._generated_actions = tuple(
            action_id
            for action_id in action_ids
            if action_id.startswith(self.generated_action_prefix)
        )
        self._base_actions = tuple(
            action_id for action_id in action_ids if action_id not in self._generated_actions
        )
        if not self._base_actions or not self._generated_actions:
            raise ValueError("branch guard requires both base and generated actions")
        self._allowed_actions = {context_id: self._base_actions for context_id in context_ids}
        self._advantages = {context_id: float("-inf") for context_id in context_ids}
        self._online_differences = {context_id: [] for context_id in context_ids}
        self._phase = "validation"

    def _update_score(self, context_id: str, action_id: str, reward: float) -> None:
        count = self._observations[context_id][action_id]
        self._scores[context_id][action_id] = float(
            reward
            if count == 0
            else self.discount * self._scores[context_id][action_id]
            + (1.0 - self.discount) * reward
        )
        self._observations[context_id][action_id] = count + 1

    def _refresh_allowed(self, context_id: str) -> None:
        scores = self._scores[context_id]
        advantage = float(
            max(scores[action_id] for action_id in self._generated_actions)
            - max(scores[action_id] for action_id in self._base_actions)
        )
        self._advantages[context_id] = advantage
        self._allowed_actions[context_id] = (
            self._all_actions if advantage > self.minimum_advantage else self._base_actions
        )

    def freeze_research_state(self) -> None:
        for context_id in self._scores:
            if self.open_from_validation:
                self._refresh_allowed(context_id)
            else:
                self._allowed_actions[context_id] = self._base_actions
        self._phase = "online"

    def _activation_lower_bound(self, context_id: str) -> float:
        values = np.asarray(self._online_differences[context_id], dtype=float)
        if values.size < self.minimum_online_observations:
            return float("-inf")
        standard_error = (
            float(values.std(ddof=1) / math.sqrt(values.size))
            if values.size > 1
            else float("inf")
        )
        return float(values.mean() - self.confidence_z * standard_error)

    def _allowed_scores(self, context_id: str) -> dict[str, float]:
        return {
            action_id: self._scores[context_id][action_id]
            for action_id in self._allowed_actions[context_id]
        }

    def select(self, context_id: str) -> str:
        scores = self._scores[context_id] if self._phase == "validation" else self._allowed_scores(context_id)
        unobserved = [
            action_id
            for action_id in scores
            if self._observations[context_id][action_id] == 0
        ]
        if unobserved:
            return str(self._rng.choice(sorted(unobserved)))
        return _argmax_with_random_tie(scores, self._rng)

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        self._update_score(context_id, action_id, reward)

    def observe_full_information(
        self, context_id: str, rewards: dict[str, float]
    ) -> None:
        if set(rewards) != set(self._scores[context_id]):
            raise ValueError("full-information rewards must cover every action")
        if self._phase == "online" and self.adapt_online and self.one_way_activation:
            scores = self._scores[context_id]
            generated = max(self._generated_actions, key=scores.get)
            base = max(self._base_actions, key=scores.get)
            self._online_differences[context_id].append(
                float(rewards[generated] - rewards[base])
            )
        for action_id, reward in rewards.items():
            self._update_score(context_id, action_id, reward)
        if self._phase == "online" and self.adapt_online:
            if self.one_way_activation:
                lower_bound = self._activation_lower_bound(context_id)
                self._advantages[context_id] = lower_bound
                if lower_bound > self.minimum_advantage:
                    self._allowed_actions[context_id] = self._all_actions
            else:
                self._refresh_allowed(context_id)

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        return {
            context_id: _recommendation_from_scores(
                self._allowed_scores(context_id),
                self._rng,
                self.ensemble_size,
                self.ensemble_temperature,
            )
            for context_id in context_ids
        }

    def audit_state(self) -> dict[str, object]:
        return {
            "mode": self._phase,
            "adapt_online": self.adapt_online,
            "open_from_validation": self.open_from_validation,
            "one_way_activation": self.one_way_activation,
            "minimum_online_observations": self.minimum_online_observations,
            "confidence_z": self.confidence_z,
            "minimum_advantage": self.minimum_advantage,
            "generated_actions": list(self._generated_actions),
            "context_advantages": dict(self._advantages),
            "open_contexts": sorted(
                context_id
                for context_id, actions in self._allowed_actions.items()
                if actions == self._all_actions
            ),
            "online_observations": {
                context_id: len(values)
                for context_id, values in self._online_differences.items()
            },
        }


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
class GraphOptimisticUCBPolicy(GraphTacitPriorUCBPolicy):
    """Use graph evidence as a decaying optimistic bonus, not pseudo-observations."""

    graph_bonus: float = 1.0

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        if not self._context_features or not self._action_features:
            raise RuntimeError("graph-optimistic policy requires configured descriptors")
        if self.graph_bonus < 0 or self.exploration < 0:
            raise ValueError("graph bonus and exploration must be non-negative")
        self._rng = np.random.default_rng(self.seed)
        self._counts = {
            context_id: {action_id: 0.0 for action_id in action_ids}
            for context_id in context_ids
        }
        self._sums = {
            context_id: {action_id: 0.0 for action_id in action_ids}
            for context_id in context_ids
        }
        self._steps = {context_id: 0 for context_id in context_ids}

    def _scores(self, context_id: str) -> dict[str, float]:
        scores: dict[str, float] = {}
        for action_id, count in self._counts[context_id].items():
            empirical = self._sums[context_id][action_id] / max(count, 1.0)
            uncertainty = self.exploration * math.sqrt(
                math.log(max(self._steps[context_id] + 2, 2)) / max(count, 1.0)
            )
            graph = self.graph_bonus * self._compatibility(
                context_id, action_id
            ) / math.sqrt(count + 1.0)
            scores[action_id] = float(empirical + uncertainty + graph)
        return scores

    def select(self, context_id: str) -> str:
        unobserved = [
            action_id
            for action_id, count in self._counts[context_id].items()
            if count == 0
        ]
        if unobserved:
            priors = {
                action_id: self._compatibility(context_id, action_id)
                for action_id in unobserved
            }
            return _argmax_with_random_tie(priors, self._rng)
        return _argmax_with_random_tie(self._scores(context_id), self._rng)

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        recommendations: dict[str, str | dict[str, float]] = {}
        for context_id in context_ids:
            empirical = {
                action_id: self._sums[context_id][action_id] / max(count, 1.0)
                + self.graph_bonus
                * self._compatibility(context_id, action_id)
                / math.sqrt(count + 1.0)
                for action_id, count in self._counts[context_id].items()
            }
            recommendations[context_id] = _recommendation_from_scores(
                empirical,
                self._rng,
                self.ensemble_size,
                self.ensemble_temperature,
            )
        return recommendations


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


@dataclass(slots=True)
class GraphResidualOverlayHedgePolicy(DiscountedContextualHedgePolicy):
    """Learn child-minus-parent edges and overlay residual experts conservatively."""

    prior_weight: float = 0.25
    overlay_cap: float = 0.5
    edge_temperature: float = 0.005
    _context_features: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _action_features: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _parents: dict[str, str] = field(default_factory=dict, init=False)
    _edge_scores: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _edge_observations: dict[str, dict[str, int]] = field(
        default_factory=dict, init=False
    )

    def configure(
        self,
        context_features: dict[str, dict[str, float]],
        action_features: dict[str, dict[str, float]],
    ) -> None:
        self._context_features = context_features
        self._action_features = action_features

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        if not self._context_features or not self._action_features:
            raise RuntimeError("graph residual policy requires configured descriptors")
        if not 0 <= self.overlay_cap <= 1:
            raise ValueError("overlay_cap must be in [0, 1]")
        if self.edge_temperature <= 0 or self.prior_weight < 0:
            raise ValueError("edge temperature must be positive and prior non-negative")
        DiscountedContextualHedgePolicy.reset(self, context_ids, action_ids)
        action_set = set(action_ids)
        parents: dict[str, str] = {}
        for action_id in action_ids:
            parent_keys = sorted(
                key.removeprefix("parent_action::")
                for key, value in self._action_features[action_id].items()
                if value > 0 and key.startswith("parent_action::")
            )
            if len(parent_keys) > 1:
                raise ValueError("residual overlay currently requires one parent per child")
            if parent_keys:
                parent = parent_keys[0]
                if parent not in action_set or parent == action_id:
                    raise ValueError("residual child references an invalid parent")
                parents[action_id] = parent
        self._parents = parents
        self._edge_scores = {
            context_id: {child: 0.0 for child in parents}
            for context_id in context_ids
        }
        self._edge_observations = {
            context_id: {child: 0 for child in parents}
            for context_id in context_ids
        }

    def _edge_prior(self, context_id: str, child: str) -> float:
        parent = self._parents[child]
        context = self._context_features[context_id]
        return float(
            context.get(f"action_prior::{child}", 0.0)
            - context.get(f"action_prior::{parent}", 0.0)
        )

    def _edge_value(self, context_id: str, child: str) -> float:
        observations = self._edge_observations[context_id][child]
        prior_scale = self.prior_weight / math.sqrt(observations + 1.0)
        return float(
            self._edge_scores[context_id][child]
            + prior_scale * self._edge_prior(context_id, child)
        )

    def select(self, context_id: str) -> str:
        scores = dict(self._scores[context_id])
        for child, parent in self._parents.items():
            scores[child] = scores[parent] + self._edge_value(context_id, child)
        return _argmax_with_random_tie(scores, self._rng)

    def observe_full_information(
        self, context_id: str, rewards: dict[str, float]
    ) -> None:
        DiscountedContextualHedgePolicy.observe_full_information(
            self, context_id, rewards
        )
        for child, parent in self._parents.items():
            difference = float(rewards[child] - rewards[parent])
            count = self._edge_observations[context_id][child]
            if count == 0:
                self._edge_scores[context_id][child] = difference
            else:
                self._edge_scores[context_id][child] = float(
                    self.discount * self._edge_scores[context_id][child]
                    + (1.0 - self.discount) * difference
                )
            self._edge_observations[context_id][child] = count + 1

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        children_by_parent: dict[str, list[str]] = {}
        for child, parent in self._parents.items():
            children_by_parent.setdefault(parent, []).append(child)
        recommendations: dict[str, str | dict[str, float]] = {}
        for context_id in context_ids:
            catalog_recommendation = _recommendation_from_scores(
                self._scores[context_id],
                self._rng,
                self.ensemble_size,
                self.ensemble_temperature,
            )
            weights = (
                {catalog_recommendation: 1.0}
                if isinstance(catalog_recommendation, str)
                else dict(catalog_recommendation)
            )
            for parent, children in children_by_parent.items():
                family = [parent, *children]
                family_weight = sum(weights.get(action_id, 0.0) for action_id in family)
                if family_weight <= 0:
                    continue
                child = max(
                    children,
                    key=lambda action_id: self._edge_value(context_id, action_id),
                )
                edge = self._edge_value(context_id, child)
                logistic = 1.0 / (1.0 + math.exp(-edge / self.edge_temperature))
                child_share = 0.5 + self.overlay_cap * (2.0 * logistic - 1.0)
                for action_id in family:
                    weights.pop(action_id, None)
                weights[parent] = family_weight * (1.0 - child_share)
                weights[child] = family_weight * child_share
            recommendations[context_id] = weights
        return recommendations


@dataclass(slots=True)
class GraphConservativeBranchPolicy:
    """Activate contextual graph branches only after paired evidence clears a bound."""

    minimum_online_observations: int = 24
    confidence_z: float = 2.58
    switch_margin: float = 0.0
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)
    _context_ids: tuple[str, ...] = field(default=(), init=False, repr=False)
    _action_ids: tuple[str, ...] = field(default=(), init=False, repr=False)
    _validation_sums: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _validation_counts: dict[str, dict[str, int]] = field(
        default_factory=dict, init=False
    )
    _champion: str | None = field(default=None, init=False)
    _online_values: dict[str, dict[str, list[float]]] = field(
        default_factory=dict, init=False
    )
    _phase: str = field(default="validation", init=False)

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        if self.minimum_online_observations <= 1:
            raise ValueError("minimum_online_observations must exceed one")
        if self.confidence_z < 0 or self.switch_margin < 0:
            raise ValueError("confidence and margin parameters must be non-negative")
        self._rng = np.random.default_rng(self.seed)
        self._context_ids = context_ids
        self._action_ids = action_ids
        self._validation_sums = {
            context_id: {action_id: 0.0 for action_id in action_ids}
            for context_id in context_ids
        }
        self._validation_counts = {
            context_id: {action_id: 0 for action_id in action_ids}
            for context_id in context_ids
        }
        self._champion = None
        self._online_values = {
            context_id: {action_id: [] for action_id in action_ids}
            for context_id in context_ids
        }
        self._phase = "validation"

    def select(self, context_id: str) -> str:
        if self._phase == "online":
            return self._recommend_one(context_id)
        unseen = [
            action_id
            for action_id, count in self._validation_counts[context_id].items()
            if count == 0
        ]
        if unseen:
            return str(self._rng.choice(sorted(unseen)))
        means = {
            action_id: self._validation_sums[context_id][action_id]
            / self._validation_counts[context_id][action_id]
            for action_id in self._action_ids
        }
        return _argmax_with_random_tie(means, self._rng)

    def _record_validation(
        self, context_id: str, action_id: str, reward: float
    ) -> None:
        self._validation_sums[context_id][action_id] += float(reward)
        self._validation_counts[context_id][action_id] += 1

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        if self._phase == "validation":
            self._record_validation(context_id, action_id, reward)
            return
        if self._champion is None:
            raise RuntimeError("conservative branch policy was not frozen")
        if action_id == self._champion:
            return
        raise ValueError(
            "selected-feedback deployment cannot estimate paired branch differences"
        )

    def observe_full_information(
        self, context_id: str, rewards: dict[str, float]
    ) -> None:
        if set(rewards) != set(self._action_ids):
            raise ValueError("full-information rewards must cover every action")
        if self._phase == "validation":
            for action_id, reward in rewards.items():
                self._record_validation(context_id, action_id, reward)
            return
        if self._champion is None:
            raise RuntimeError("conservative branch policy was not frozen")
        champion_reward = float(rewards[self._champion])
        for action_id, reward in rewards.items():
            if action_id == self._champion:
                continue
            self._online_values[context_id][action_id].append(
                float(reward) - champion_reward
            )

    def freeze_research_state(self) -> None:
        """Freeze the global validation parent before prequential deployment."""

        context_means: dict[str, dict[str, float]] = {}
        for context_id in self._context_ids:
            context_means[context_id] = {}
            for action_id in self._action_ids:
                count = self._validation_counts[context_id][action_id]
                if count == 0:
                    raise ValueError("cannot freeze an action without validation evidence")
                context_means[context_id][action_id] = (
                    self._validation_sums[context_id][action_id] / count
                )
        global_means = {
            action_id: float(
                np.mean(
                    [context_means[context_id][action_id] for context_id in self._context_ids]
                )
            )
            for action_id in self._action_ids
        }
        self._champion = _argmax_with_random_tie(global_means, self._rng)
        self._phase = "online"

    def _lower_bound(self, context_id: str, action_id: str) -> float:
        values = np.asarray(self._online_values[context_id][action_id], dtype=float)
        if values.size < self.minimum_online_observations:
            return float("-inf")
        standard_error = (
            float(values.std(ddof=1) / math.sqrt(values.size))
            if values.size > 1
            else float("inf")
        )
        return float(values.mean() - self.confidence_z * standard_error)

    def _recommend_one(self, context_id: str) -> str:
        if self._champion is None:
            raise RuntimeError("conservative branch policy was not frozen")
        lower_bounds = {
            action_id: self._lower_bound(context_id, action_id)
            for action_id in self._action_ids
            if action_id != self._champion
        }
        qualified = {
            action_id: value
            for action_id, value in lower_bounds.items()
            if value > self.switch_margin
        }
        if not qualified:
            return self._champion
        return max(qualified, key=lambda action_id: (qualified[action_id], action_id))

    def recommend(self, context_ids: tuple[str, ...]) -> dict[str, str]:
        return {
            context_id: self._recommend_one(context_id) for context_id in context_ids
        }


@dataclass(slots=True)
class GraphTypedPolicyRouter(DiscountedContextualHedgePolicy):
    """Route a factor family to global, contextual, or adaptive graph learning."""

    global_routes: list[dict[str, str]] = field(default_factory=list)
    contextual_routes: list[dict[str, str]] = field(default_factory=list)
    _context_features: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _action_features: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _mode: str = field(default="validation", init=False)
    _global_champion: str | None = field(default=None, init=False)
    _context_champions: dict[str, str] = field(default_factory=dict, init=False)

    def configure(
        self,
        context_features: dict[str, dict[str, float]],
        action_features: dict[str, dict[str, float]],
    ) -> None:
        self._context_features = context_features
        self._action_features = action_features

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        if not self._action_features:
            raise RuntimeError("typed policy router requires action descriptors")
        DiscountedContextualHedgePolicy.reset(self, context_ids, action_ids)
        self._mode = "validation"
        self._global_champion = None
        self._context_champions = {}

    def _matches(self, action_id: str, route: dict[str, str]) -> bool:
        features = self._action_features[action_id]
        return all(
            features.get(f"{field_name}::{category}", 0.0) > 0
            for field_name, category in route.items()
        )

    def freeze_research_state(self) -> None:
        context_ids = tuple(self._scores)
        action_ids = tuple(next(iter(self._scores.values())))
        global_scores = {
            action_id: float(
                np.mean([self._scores[context_id][action_id] for context_id in context_ids])
            )
            for action_id in action_ids
        }
        self._global_champion = _argmax_with_random_tie(global_scores, self._rng)
        self._context_champions = {
            context_id: _argmax_with_random_tie(self._scores[context_id], self._rng)
            for context_id in context_ids
        }
        if any(
            self._matches(self._global_champion, route)
            for route in self.global_routes
        ):
            self._mode = "global"
        elif any(
            self._matches(self._global_champion, route)
            for route in self.contextual_routes
        ):
            self._mode = "contextual"
        else:
            self._mode = "adaptive"

    def select(self, context_id: str) -> str:
        if self._mode == "global":
            if self._global_champion is None:
                raise RuntimeError("typed policy router was not frozen")
            return self._global_champion
        if self._mode == "contextual":
            return self._context_champions[context_id]
        return DiscountedContextualHedgePolicy.select(self, context_id)

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        if self._mode in {"validation", "adaptive"}:
            DiscountedContextualHedgePolicy.update(
                self, context_id, action_id, reward
            )

    def observe_full_information(
        self, context_id: str, rewards: dict[str, float]
    ) -> None:
        if self._mode in {"validation", "adaptive"}:
            DiscountedContextualHedgePolicy.observe_full_information(
                self, context_id, rewards
            )

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        if self._mode == "global":
            if self._global_champion is None:
                raise RuntimeError("typed policy router was not frozen")
            return {context_id: self._global_champion for context_id in context_ids}
        if self._mode == "contextual":
            return {
                context_id: self._context_champions[context_id]
                for context_id in context_ids
            }
        return DiscountedContextualHedgePolicy.recommend(self, context_ids)

    def audit_state(self) -> dict[str, object]:
        return {
            "mode": self._mode,
            "global_champion": self._global_champion,
            "context_champions": dict(self._context_champions),
            "global_routes": [dict(route) for route in self.global_routes],
            "contextual_routes": [dict(route) for route in self.contextual_routes],
        }


@dataclass(slots=True)
class GraphCatalogPolicyRouter:
    """Route each context between a base catalog and a typed generated catalog."""

    discount: float = 0.9
    ensemble_size: int = 9
    ensemble_temperature: float = 0.005
    seed: int = 0
    generated_action_prefix: str = "graph-"
    minimum_validation_advantage: float = 0.0
    minimum_validation_consistency: float = 0.0
    validation_block_size: int = 12
    adapt_online: bool = False
    online_meta_discount: float = 0.9
    online_meta_temperature: float = 0.005
    minimum_base_weight: float = 0.2
    global_routes: list[dict[str, str]] = field(default_factory=list)
    contextual_routes: list[dict[str, str]] = field(default_factory=list)
    _context_features: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _action_features: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _base_policy: DiscountedContextualHedgePolicy | None = field(
        default=None, init=False
    )
    _generated_policy: GraphTypedPolicyRouter | None = field(
        default=None, init=False
    )
    _base_actions: tuple[str, ...] = field(default=(), init=False)
    _action_ids: tuple[str, ...] = field(default=(), init=False)
    _pending: dict[str, tuple[str, str]] = field(default_factory=dict, init=False)
    _base_rewards: dict[str, list[float]] = field(default_factory=dict, init=False)
    _generated_rewards: dict[str, list[float]] = field(
        default_factory=dict, init=False
    )
    _validation_sums: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _validation_counts: dict[str, dict[str, int]] = field(
        default_factory=dict, init=False
    )
    _validation_reward_series: dict[str, dict[str, tuple[float, ...]]] = field(
        default_factory=dict, init=False
    )
    _routes: dict[str, str] = field(default_factory=dict, init=False)
    _base_recommendations: dict[str, str | dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _generated_recommendations: dict[str, str | dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _validation_advantages: dict[str, float] = field(
        default_factory=dict, init=False
    )
    _validation_consistency: dict[str, float] = field(
        default_factory=dict, init=False
    )
    _online_meta_scores: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _pending_recommendations: dict[
        str,
        tuple[str | dict[str, float], str | dict[str, float]],
    ] = field(default_factory=dict, init=False)
    _online_branch_weights: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _phase: str = field(default="validation", init=False)

    def configure(
        self,
        context_features: dict[str, dict[str, float]],
        action_features: dict[str, dict[str, float]],
    ) -> None:
        self._context_features = context_features
        self._action_features = action_features

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        if not self._action_features:
            raise RuntimeError("catalog policy router requires action descriptors")
        if not 0.0 <= self.minimum_validation_consistency <= 1.0:
            raise ValueError("minimum_validation_consistency must be in [0, 1]")
        if self.validation_block_size <= 0:
            raise ValueError("validation_block_size must be positive")
        if not 0.0 <= self.online_meta_discount < 1.0:
            raise ValueError("online_meta_discount must be in [0, 1)")
        if self.online_meta_temperature <= 0.0:
            raise ValueError("online_meta_temperature must be positive")
        if not 0.0 <= self.minimum_base_weight < 1.0:
            raise ValueError("minimum_base_weight must be in [0, 1)")
        self._action_ids = action_ids
        generated_actions = tuple(
            action_id
            for action_id in action_ids
            if action_id.startswith(self.generated_action_prefix)
        )
        if not generated_actions or len(generated_actions) == len(action_ids):
            raise ValueError("catalog policy router requires base and generated actions")
        # The untyped branch must see the same shared action catalog as the
        # standalone baseline. Otherwise abstention changes the action space
        # and the candidate is not a fair paired comparison.
        self._base_actions = tuple(action_ids)
        self._base_policy = DiscountedContextualHedgePolicy(
            discount=self.discount,
            ensemble_size=self.ensemble_size,
            ensemble_temperature=self.ensemble_temperature,
            seed=self.seed,
        )
        self._generated_policy = GraphTypedPolicyRouter(
            discount=self.discount,
            ensemble_size=self.ensemble_size,
            ensemble_temperature=self.ensemble_temperature,
            seed=self.seed,
            global_routes=[dict(route) for route in self.global_routes],
            contextual_routes=[dict(route) for route in self.contextual_routes],
        )
        self._generated_policy.configure(
            self._context_features, self._action_features
        )
        self._base_policy.reset(context_ids, self._base_actions)
        self._generated_policy.reset(context_ids, action_ids)
        self._pending = {}
        self._base_rewards = {context_id: [] for context_id in context_ids}
        self._generated_rewards = {context_id: [] for context_id in context_ids}
        self._validation_sums = {
            context_id: {action_id: 0.0 for action_id in action_ids}
            for context_id in context_ids
        }
        self._validation_counts = {
            context_id: {action_id: 0 for action_id in action_ids}
            for context_id in context_ids
        }
        self._validation_reward_series = {
            context_id: {} for context_id in context_ids
        }
        self._routes = {context_id: "base" for context_id in context_ids}
        self._base_recommendations = {}
        self._generated_recommendations = {}
        self._validation_advantages = {}
        self._validation_consistency = {}
        self._online_meta_scores = {
            context_id: {"base": 0.0, "generated": 0.0}
            for context_id in context_ids
        }
        self._pending_recommendations = {}
        self._online_branch_weights = {
            context_id: {"base": 1.0, "generated": 0.0}
            for context_id in context_ids
        }
        self._phase = "validation"

    def _policies(
        self,
    ) -> tuple[DiscountedContextualHedgePolicy, GraphTypedPolicyRouter]:
        if self._base_policy is None or self._generated_policy is None:
            raise RuntimeError("catalog policy router was not reset")
        return self._base_policy, self._generated_policy

    def select(self, context_id: str) -> str:
        base, generated = self._policies()
        base_action = base.select(context_id)
        generated_action = generated.select(context_id)
        self._pending[context_id] = (base_action, generated_action)
        if self._phase == "online":
            return (
                generated_action
                if self._routes[context_id] == "generated"
                else base_action
            )
        return generated_action

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        base, generated = self._policies()
        generated.update(context_id, action_id, reward)
        if action_id in self._base_actions:
            base.update(context_id, action_id, reward)

    def observe_full_information(
        self, context_id: str, rewards: dict[str, float]
    ) -> None:
        if set(rewards) != set(self._action_ids):
            raise ValueError("full-information rewards must cover every action")
        base, generated = self._policies()
        if self._phase == "validation":
            if context_id not in self._pending:
                raise RuntimeError("validation feedback arrived without a selection")
            base_action, generated_action = self._pending.pop(context_id)
            self._base_rewards[context_id].append(float(rewards[base_action]))
            self._generated_rewards[context_id].append(
                float(rewards[generated_action])
            )
            for action_id, reward in rewards.items():
                self._validation_sums[context_id][action_id] += float(reward)
                self._validation_counts[context_id][action_id] += 1
        elif self.adapt_online and context_id in self._pending_recommendations:
            base_recommendation, generated_recommendation = (
                self._pending_recommendations.pop(context_id)
            )
            branch_rewards = {
                "base": self._realized_recommendation_reward(
                    base_recommendation, rewards
                ),
                "generated": self._realized_recommendation_reward(
                    generated_recommendation, rewards
                ),
            }
            for branch, branch_reward in branch_rewards.items():
                previous = self._online_meta_scores[context_id][branch]
                self._online_meta_scores[context_id][branch] = float(
                    self.online_meta_discount * previous
                    + (1.0 - self.online_meta_discount) * branch_reward
                )
        base.observe_full_information(
            context_id,
            {action_id: rewards[action_id] for action_id in self._base_actions},
        )
        generated.observe_full_information(context_id, rewards)

    def observe_validation_evidence(
        self,
        context_id: str,
        action_id: str,
        rewards: tuple[float, ...],
    ) -> None:
        """Retain point-in-time validation rewards for stability gating.

        The workflow calls this only for rewards visible under the configured
        feedback contract. The router therefore abstains when a complete
        validation series is unavailable instead of silently treating missing
        evidence as stable.
        """

        if self._phase != "validation":
            return
        if not rewards:
            raise ValueError("validation evidence must not be empty")
        self._validation_reward_series[context_id][action_id] = tuple(
            float(value) for value in rewards
        )

    def freeze_research_state(self) -> None:
        base, generated = self._policies()
        generated.freeze_research_state()
        base_recommendations = base.recommend(tuple(self._routes))
        generated_recommendations = generated.recommend(tuple(self._routes))
        self._base_recommendations = dict(base_recommendations)
        self._generated_recommendations = dict(generated_recommendations)

        def utility(context_id: str, recommendation: str | dict[str, float]) -> float:
            weights = (
                {recommendation: 1.0}
                if isinstance(recommendation, str)
                else recommendation
            )
            total = sum(float(value) for value in weights.values())
            if total <= 0:
                raise ValueError("policy recommendation must have positive weight")
            return float(
                sum(
                    float(weight)
                    * self._validation_sums[context_id][action_id]
                    / max(self._validation_counts[context_id][action_id], 1)
                    for action_id, weight in weights.items()
                )
                / total
            )

        def utility_series(
            context_id: str, recommendation: str | dict[str, float]
        ) -> np.ndarray:
            weights = (
                {recommendation: 1.0}
                if isinstance(recommendation, str)
                else recommendation
            )
            total = sum(float(value) for value in weights.values())
            if total <= 0:
                raise ValueError("policy recommendation must have positive weight")
            series = [
                self._validation_reward_series[context_id].get(action_id)
                for action_id in weights
            ]
            if any(values is None for values in series):
                raise ValueError(
                    "stability gating requires complete validation evidence"
                )
            lengths = {len(values) for values in series if values is not None}
            if len(lengths) != 1:
                raise ValueError("validation evidence series must be aligned")
            return sum(
                float(weight) * np.asarray(values, dtype=float)
                for weight, values in zip(weights.values(), series)
            ) / total

        for context_id in self._routes:
            advantage = utility(
                context_id, generated_recommendations[context_id]
            ) - utility(context_id, base_recommendations[context_id])
            self._validation_advantages[context_id] = advantage
            try:
                if self.minimum_validation_consistency <= 0.0:
                    raise ValueError("stability gating disabled")
                difference = utility_series(
                    context_id, generated_recommendations[context_id]
                ) - utility_series(context_id, base_recommendations[context_id])
                block_means = [
                    float(np.mean(block))
                    for block in np.array_split(
                        difference,
                        max(
                            1,
                            int(
                                np.ceil(
                                    len(difference) / self.validation_block_size
                                )
                            ),
                        ),
                    )
                    if len(block) > 0
                ]
                consistency = float(
                    np.mean([value >= 0.0 for value in block_means])
                )
            except ValueError as error:
                consistency = (
                    1.0
                    if str(error) == "stability gating disabled"
                    else 0.0
                )
            self._validation_consistency[context_id] = consistency
            self._routes[context_id] = (
                "generated"
                if (
                    advantage > self.minimum_validation_advantage
                    and consistency >= self.minimum_validation_consistency
                )
                else "base"
            )
            self._online_meta_scores[context_id] = {
                "base": 0.0,
                "generated": float(advantage),
            }
        self._phase = "online"

    @staticmethod
    def _normalized_recommendation(
        recommendation: str | dict[str, float],
    ) -> dict[str, float]:
        weights = (
            {recommendation: 1.0}
            if isinstance(recommendation, str)
            else {key: float(value) for key, value in recommendation.items()}
        )
        total = sum(weights.values())
        if total <= 0.0:
            raise ValueError("policy recommendation must have positive weight")
        return {key: value / total for key, value in weights.items()}

    @classmethod
    def _realized_recommendation_reward(
        cls,
        recommendation: str | dict[str, float],
        rewards: dict[str, float],
    ) -> float:
        weights = cls._normalized_recommendation(recommendation)
        return float(
            sum(weight * float(rewards[action_id]) for action_id, weight in weights.items())
        )

    def _meta_weights(self, context_id: str) -> dict[str, float]:
        scores = self._online_meta_scores[context_id]
        values = np.asarray([scores["base"], scores["generated"]], dtype=float)
        logits = (values - values.max()) / self.online_meta_temperature
        raw = np.exp(np.clip(logits, -50.0, 50.0))
        raw = raw / raw.sum()
        base_weight = max(float(raw[0]), self.minimum_base_weight)
        generated_weight = 1.0 - base_weight
        return {"base": base_weight, "generated": generated_weight}

    def _blend_recommendations(
        self,
        base_recommendation: str | dict[str, float],
        generated_recommendation: str | dict[str, float],
        branch_weights: dict[str, float],
    ) -> dict[str, float]:
        blended: dict[str, float] = {}
        for branch, recommendation in (
            ("base", base_recommendation),
            ("generated", generated_recommendation),
        ):
            for action_id, action_weight in self._normalized_recommendation(
                recommendation
            ).items():
                blended[action_id] = blended.get(action_id, 0.0) + (
                    branch_weights[branch] * action_weight
                )
        return blended

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        base, generated = self._policies()
        base_recommendations = base.recommend(context_ids)
        generated_recommendations = generated.recommend(context_ids)
        recommendations: dict[str, str | dict[str, float]] = {}
        for context_id in context_ids:
            if self._phase == "online" and self.adapt_online:
                branch_weights = self._meta_weights(context_id)
                self._online_branch_weights[context_id] = branch_weights
                self._pending_recommendations[context_id] = (
                    base_recommendations[context_id],
                    generated_recommendations[context_id],
                )
                recommendations[context_id] = self._blend_recommendations(
                    base_recommendations[context_id],
                    generated_recommendations[context_id],
                    branch_weights,
                )
            else:
                recommendations[context_id] = (
                    generated_recommendations[context_id]
                    if self._routes[context_id] == "generated"
                    else base_recommendations[context_id]
                )
        return recommendations

    def audit_state(self) -> dict[str, object]:
        _, generated = self._policies()
        return {
            "mode": self._phase,
            "routes": dict(self._routes),
            "validation_advantages": {
                context_id: float(self._validation_advantages[context_id])
                for context_id in self._routes
            },
            "validation_consistency": {
                context_id: float(self._validation_consistency[context_id])
                for context_id in self._routes
            },
            "minimum_validation_consistency": self.minimum_validation_consistency,
            "validation_block_size": self.validation_block_size,
            "adapt_online": self.adapt_online,
            "online_meta_scores": {
                context_id: dict(scores)
                for context_id, scores in self._online_meta_scores.items()
            },
            "online_branch_weights": {
                context_id: dict(weights)
                for context_id, weights in self._online_branch_weights.items()
            },
            "base_recommendations": dict(self._base_recommendations),
            "generated_recommendations": dict(self._generated_recommendations),
            "generated_policy": generated.audit_state(),
        }

    def _recommendation_utility(
        self, context_id: str, recommendation: str | dict[str, float]
    ) -> float:
        weights = (
            {recommendation: 1.0}
            if isinstance(recommendation, str)
            else recommendation
        )
        total = sum(float(value) for value in weights.values())
        return float(
            sum(
                float(weight)
                * self._validation_sums[context_id][action_id]
                / max(self._validation_counts[context_id][action_id], 1)
                for action_id, weight in weights.items()
            )
            / total
        )



@dataclass(slots=True)
class GraphPolicyMixtureHedge(DiscountedContextualHedgePolicy):
    """Aggregate policy granularities and graph abstractions with delayed feedback."""

    global_weight: float = 0.5
    group_weight: float = 0.25
    prior_weight: float = 0.1
    meta_discount: float = 0.9
    meta_temperature: float = 0.005
    minimum_expert_weight: float = 0.05
    complexity_penalty: float = 0.001
    group_prefixes: tuple[str, ...] = (
        "representation",
        "model_family",
        "signal_direction",
        "interaction",
    )
    _context_features: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _action_features: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _global_scores: dict[str, float] = field(default_factory=dict, init=False)
    _group_scores: dict[str, float] = field(default_factory=dict, init=False)
    _global_champion: str | None = field(default=None, init=False)
    _context_champions: dict[str, str] = field(default_factory=dict, init=False)
    _meta_scores: dict[str, dict[str, float]] = field(
        default_factory=dict, init=False
    )
    _last_experts: dict[str, dict[str, dict[str, float]]] = field(
        default_factory=dict, init=False
    )
    _rounds: dict[str, int] = field(default_factory=dict, init=False)
    _phase: str = field(default="validation", init=False)

    _EXPERTS = ("global", "contextual", "adaptive", "graph")

    def configure(
        self,
        context_features: dict[str, dict[str, float]],
        action_features: dict[str, dict[str, float]],
    ) -> None:
        self._context_features = context_features
        self._action_features = action_features

    def _group_keys(self, action_id: str) -> tuple[str, ...]:
        prefixes = tuple(f"{value}::" for value in self.group_prefixes)
        return tuple(
            sorted(
                key
                for key, value in self._action_features[action_id].items()
                if value > 0 and key.startswith(prefixes)
            )
        )

    def reset(self, context_ids: tuple[str, ...], action_ids: tuple[str, ...]) -> None:
        if not self._context_features or not self._action_features:
            raise RuntimeError("graph policy mixture requires configured descriptors")
        if not 0 <= self.meta_discount < 1:
            raise ValueError("meta_discount must be in [0, 1)")
        if self.meta_temperature <= 0:
            raise ValueError("meta_temperature must be positive")
        if not 0 <= self.minimum_expert_weight < 1 / len(self._EXPERTS):
            raise ValueError("minimum_expert_weight is outside the feasible range")
        if min(self.global_weight, self.group_weight, self.prior_weight) < 0:
            raise ValueError("graph mixture weights must be non-negative")
        DiscountedContextualHedgePolicy.reset(self, context_ids, action_ids)
        self._global_scores = {action_id: 0.0 for action_id in action_ids}
        self._group_scores = {
            key: 0.0
            for action_id in action_ids
            for key in self._group_keys(action_id)
        }
        self._global_champion = None
        self._context_champions = {}
        self._meta_scores = {
            context_id: {expert: 0.0 for expert in self._EXPERTS}
            for context_id in context_ids
        }
        self._last_experts = {}
        self._rounds = {context_id: 0 for context_id in context_ids}
        self._phase = "validation"

    @staticmethod
    def _softmax(scores: dict[str, float], temperature: float) -> dict[str, float]:
        keys = tuple(sorted(scores))
        values = np.asarray([scores[key] for key in keys], dtype=float)
        logits = (values - values.max()) / temperature
        weights = np.exp(np.clip(logits, -50.0, 50.0))
        weights /= weights.sum()
        return {key: float(value) for key, value in zip(keys, weights)}

    def _action_distribution(self, scores: dict[str, float]) -> dict[str, float]:
        recommendation = _recommendation_from_scores(
            scores,
            self._rng,
            self.ensemble_size,
            self.ensemble_temperature,
        )
        return (
            {recommendation: 1.0}
            if isinstance(recommendation, str)
            else dict(recommendation)
        )

    def _compatibility(self, context_id: str, action_id: str) -> float:
        context = self._context_features[context_id]
        direct = float(context.get(f"action_prior::{action_id}", 0.0))
        abstractions = [
            float(context.get(key, 0.0)) for key in self._group_keys(action_id)
        ]
        return float(np.mean(abstractions)) if abstractions else direct

    def _graph_scores(self, context_id: str) -> dict[str, float]:
        prior_scale = self.prior_weight / math.sqrt(self._rounds[context_id] + 1.0)
        denominator = 1.0 + self.global_weight + self.group_weight
        scores: dict[str, float] = {}
        for action_id, local in self._scores[context_id].items():
            groups = self._group_keys(action_id)
            group_score = (
                float(np.mean([self._group_scores[key] for key in groups]))
                if groups
                else 0.0
            )
            scores[action_id] = float(
                (
                    local
                    + self.global_weight * self._global_scores[action_id]
                    + self.group_weight * group_score
                )
                / denominator
                + prior_scale * self._compatibility(context_id, action_id)
            )
        return scores

    def _expert_distributions(
        self, context_id: str
    ) -> dict[str, dict[str, float]]:
        if self._global_champion is None:
            raise RuntimeError("graph policy mixture was not frozen")
        return {
            "global": {self._global_champion: 1.0},
            "contextual": {self._context_champions[context_id]: 1.0},
            "adaptive": self._action_distribution(self._scores[context_id]),
            "graph": self._action_distribution(self._graph_scores(context_id)),
        }

    def _meta_weights(self, context_id: str) -> dict[str, float]:
        raw = self._softmax(self._meta_scores[context_id], self.meta_temperature)
        floor = self.minimum_expert_weight
        residual = 1.0 - floor * len(self._EXPERTS)
        return {expert: floor + residual * raw[expert] for expert in self._EXPERTS}

    def select(self, context_id: str) -> str:
        if self._phase == "validation":
            return _argmax_with_random_tie(self._graph_scores(context_id), self._rng)
        recommendation = self.recommend((context_id,))[context_id]
        if isinstance(recommendation, str):
            return recommendation
        return _argmax_with_random_tie(recommendation, self._rng)

    def _update_graph_scores(self, context_id: str, rewards: dict[str, float]) -> None:
        DiscountedContextualHedgePolicy.observe_full_information(
            self, context_id, rewards
        )
        for action_id, reward in rewards.items():
            self._global_scores[action_id] = float(
                self.discount * self._global_scores[action_id]
                + (1.0 - self.discount) * reward
            )
        grouped: dict[str, list[float]] = {}
        for action_id, reward in rewards.items():
            for key in self._group_keys(action_id):
                grouped.setdefault(key, []).append(float(reward))
        for key, values in grouped.items():
            group_reward = float(np.mean(values))
            self._group_scores[key] = float(
                self.discount * self._group_scores[key]
                + (1.0 - self.discount) * group_reward
            )
        self._rounds[context_id] += 1

    def observe_full_information(
        self, context_id: str, rewards: dict[str, float]
    ) -> None:
        if self._phase == "online" and context_id in self._last_experts:
            for expert, distribution in self._last_experts[context_id].items():
                expert_reward = sum(
                    weight * float(rewards[action_id])
                    for action_id, weight in distribution.items()
                )
                self._meta_scores[context_id][expert] = float(
                    self.meta_discount * self._meta_scores[context_id][expert]
                    + (1.0 - self.meta_discount) * expert_reward
                )
        self._update_graph_scores(context_id, rewards)

    def update(self, context_id: str, action_id: str, reward: float) -> None:
        if self._phase == "online":
            raise ValueError("graph policy mixture requires full-information feedback")
        DiscountedContextualHedgePolicy.update(self, context_id, action_id, reward)

    def freeze_research_state(self) -> None:
        context_ids = tuple(self._scores)
        action_ids = tuple(next(iter(self._scores.values())))
        global_scores = {
            action_id: float(
                np.mean([self._scores[context_id][action_id] for context_id in context_ids])
            )
            for action_id in action_ids
        }
        self._global_champion = _argmax_with_random_tie(global_scores, self._rng)
        self._context_champions = {
            context_id: _argmax_with_random_tie(self._scores[context_id], self._rng)
            for context_id in context_ids
        }
        penalties = {
            "global": 0.0,
            "contextual": self.complexity_penalty,
            "adaptive": 1.5 * self.complexity_penalty,
            "graph": 2.0 * self.complexity_penalty,
        }
        for context_id in context_ids:
            experts = self._expert_distributions(context_id)
            for expert, distribution in experts.items():
                utility = sum(
                    weight * self._scores[context_id][action_id]
                    for action_id, weight in distribution.items()
                )
                self._meta_scores[context_id][expert] = float(
                    utility - penalties[expert]
                )
        self._phase = "online"

    def recommend(
        self, context_ids: tuple[str, ...]
    ) -> dict[str, str | dict[str, float]]:
        if self._phase == "validation":
            return {
                context_id: self._action_distribution(self._graph_scores(context_id))
                for context_id in context_ids
            }
        recommendations: dict[str, dict[str, float]] = {}
        for context_id in context_ids:
            experts = self._expert_distributions(context_id)
            meta = self._meta_weights(context_id)
            combined: dict[str, float] = {}
            for expert, distribution in experts.items():
                for action_id, action_weight in distribution.items():
                    combined[action_id] = combined.get(action_id, 0.0) + (
                        meta[expert] * action_weight
                    )
            total = sum(combined.values())
            recommendations[context_id] = {
                action_id: value / total for action_id, value in combined.items()
            }
            self._last_experts[context_id] = experts
        return recommendations

    def audit_state(self) -> dict[str, object]:
        return {
            "mode": "online-policy-mixture" if self._phase == "online" else self._phase,
            "global_champion": self._global_champion,
            "context_champions": dict(self._context_champions),
            "meta_weights": {
                context_id: self._meta_weights(context_id)
                for context_id in self._meta_scores
            }
            if self._phase == "online"
            else {},
            "group_prefixes": list(self.group_prefixes),
        }

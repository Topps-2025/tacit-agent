"""Dependence-aware statistical comparisons for backtest return streams."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def circular_block_bootstrap_difference(
    first: np.ndarray,
    second: np.ndarray,
    *,
    annualization: int,
    block_length: int,
    samples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Compare paired return streams while preserving local serial dependence."""

    first_values = np.asarray(first, dtype=float)
    second_values = np.asarray(second, dtype=float)
    if first_values.ndim != 1 or second_values.ndim != 1:
        raise ValueError("bootstrap inputs must be one-dimensional")
    if first_values.shape != second_values.shape or first_values.size == 0:
        raise ValueError("bootstrap inputs must be non-empty and aligned")
    if not np.isfinite(first_values).all() or not np.isfinite(second_values).all():
        raise ValueError("bootstrap inputs must contain only finite values")
    if annualization <= 0 or block_length <= 0 or samples <= 0:
        raise ValueError("annualization, block_length, and samples must be positive")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be in (0, 1)")

    observations = first_values.size
    effective_block_length = min(block_length, observations)
    blocks = math.ceil(observations / effective_block_length)
    generator = np.random.default_rng(seed)
    starts = generator.integers(0, observations, size=(samples, blocks))
    offsets = np.arange(effective_block_length)
    indices = (starts[..., None] + offsets) % observations
    indices = indices.reshape(samples, -1)[:, :observations]

    differences = first_values - second_values
    annualized_samples = differences[indices].mean(axis=1) * annualization
    first_wealth = np.prod(1.0 + first_values[indices], axis=1)
    second_wealth = np.prod(1.0 + second_values[indices], axis=1)
    cumulative_samples = first_wealth - second_wealth
    tail = (1.0 - confidence_level) / 2.0

    return {
        "observations": int(observations),
        "annualization": int(annualization),
        "block_length": int(effective_block_length),
        "bootstrap_samples": int(samples),
        "confidence_level": float(confidence_level),
        "annualized_mean_difference": float(differences.mean() * annualization),
        "annualized_mean_ci": [
            float(np.quantile(annualized_samples, tail)),
            float(np.quantile(annualized_samples, 1.0 - tail)),
        ],
        "cumulative_wealth_difference": float(
            np.prod(1.0 + first_values) - np.prod(1.0 + second_values)
        ),
        "cumulative_wealth_difference_ci": [
            float(np.quantile(cumulative_samples, tail)),
            float(np.quantile(cumulative_samples, 1.0 - tail)),
        ],
        "one_sided_p_value": float(
            (np.count_nonzero(annualized_samples <= 0.0) + 1) / (samples + 1)
        ),
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Return Holm family-wise-error adjusted p-values keyed like the input."""

    if any(not 0.0 <= value <= 1.0 for value in p_values.values()):
        raise ValueError("p-values must be in [0, 1]")
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    count = len(ordered)
    for rank, (name, value) in enumerate(ordered):
        candidate = min(1.0, (count - rank) * value)
        running_max = max(running_max, candidate)
        adjusted[name] = running_max
    return adjusted

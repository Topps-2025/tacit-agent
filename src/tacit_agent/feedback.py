"""Validation-feedback samplers shared fairly across research policies."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class BootstrapMeanSampler:
    """Return deterministic bootstrap means from a fixed validation reward series."""

    sample_size: int = 5
    seed: int = 0

    def __post_init__(self) -> None:
        if self.sample_size <= 0:
            raise ValueError("sample_size must be positive")

    def sample(
        self,
        context_id: str,
        action_id: str,
        rewards: tuple[float, ...],
        pull_index: int,
    ) -> float:
        if not rewards:
            raise ValueError("validation reward series must not be empty")
        key = f"{self.seed}|{context_id}|{action_id}|{pull_index}".encode()
        derived_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        rng = np.random.default_rng(derived_seed)
        indices = rng.integers(0, len(rewards), size=self.sample_size)
        values = np.asarray(rewards, dtype=float)[indices]
        return float(values.mean())


@dataclass(slots=True)
class DeterministicMeanSampler:
    """Return the observed validation mean without injecting sampling noise."""

    def sample(
        self,
        context_id: str,
        action_id: str,
        rewards: tuple[float, ...],
        pull_index: int,
    ) -> float:
        del context_id, action_id, pull_index
        if not rewards:
            raise ValueError("validation reward series must not be empty")
        return float(np.asarray(rewards, dtype=float).mean())

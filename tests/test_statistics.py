from __future__ import annotations

import numpy as np

from tacit_agent.statistics import circular_block_bootstrap_difference, holm_adjust


def test_block_bootstrap_detects_uniform_positive_difference() -> None:
    first = np.full(120, 0.02)
    second = np.full(120, 0.01)

    result = circular_block_bootstrap_difference(
        first,
        second,
        annualization=12,
        block_length=12,
        samples=999,
        seed=7,
    )

    assert result["annualized_mean_difference"] == 0.12
    assert result["annualized_mean_ci"][0] > 0
    assert result["one_sided_p_value"] <= 0.002


def test_holm_adjustment_is_monotone_in_sorted_order() -> None:
    adjusted = holm_adjust({"a": 0.01, "b": 0.03, "c": 0.2})

    assert adjusted == {"a": 0.03, "b": 0.06, "c": 0.2}

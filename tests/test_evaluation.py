import numpy as np
import pandas as pd

from tacit_agent.evaluation import QuantileLongShortBacktester, top_quantile_long_only_rewards


def test_backtester_reports_long_only_and_beta_metrics() -> None:
    frame = pd.DataFrame(
        {
            "date": ["2025-01-01"] * 4 + ["2025-01-02"] * 4,
            "asset": ["A", "B", "C", "D"] * 2,
            "target": [0.04, 0.02, -0.01, -0.02, 0.03, 0.01, -0.01, -0.03],
        }
    )
    predictions = np.asarray([4, 3, 2, 1, 4, 3, 2, 1], dtype=float)

    metrics = QuantileLongShortBacktester(
        quantile=0.25, transaction_cost_bps=0.0
    ).evaluate(frame, predictions)

    assert metrics["long_only_cumulative_return"] > metrics["benchmark_cumulative_return"]
    assert metrics["annualized_alpha"] > 0
    assert "information_ratio" in metrics
    assert "market_beta" in metrics


def test_backtester_trace_matches_reported_cumulative_returns() -> None:
    frame = pd.DataFrame(
        {
            "date": ["2025-01-01"] * 4 + ["2025-02-01"] * 4,
            "asset": ["A", "B", "C", "D"] * 2,
            "target": [0.04, 0.02, -0.01, -0.02, 0.03, 0.01, -0.01, -0.03],
            "market": [0.01] * 4 + [0.02] * 4,
        }
    )
    predictions = np.asarray([4, 3, 2, 1, 4, 3, 2, 1], dtype=float)
    backtester = QuantileLongShortBacktester(
        quantile=0.25, transaction_cost_bps=0.0, annualization=12
    )

    metrics, trace = backtester.evaluate_with_trace(
        frame, predictions, benchmark_column="market"
    )

    long_only = np.asarray(trace["long_only_returns"], dtype=float)
    benchmark = np.asarray(trace["benchmark_returns"], dtype=float)
    assert trace["dates"] == ["2025-01-01", "2025-02-01"]
    assert np.prod(1.0 + long_only) - 1.0 == metrics["long_only_cumulative_return"]
    assert np.prod(1.0 + benchmark) - 1.0 == metrics["benchmark_cumulative_return"]
    assert np.allclose(
        np.asarray(trace["active_returns"], dtype=float), long_only - benchmark
    )


def test_top_quantile_reward_uses_only_current_date_cross_section() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-31"] * 4),
            "target": [0.01, 0.02, -0.01, 0.03],
        }
    )
    rewards = top_quantile_long_only_rewards(
        frame, np.asarray([0.1, 0.4, 0.2, 0.3]), quantile=0.5
    )

    assert rewards.iloc[0] == 0.025


def test_rebalance_frequency_reduces_turnover_under_changing_scores() -> None:
    frame = pd.DataFrame(
        {
            "date": ["2025-01-01"] * 4 + ["2025-02-01"] * 4,
            "asset": ["A", "B", "C", "D"] * 2,
            "target": [0.0] * 8,
        }
    )
    predictions = np.asarray([4, 3, 2, 1, 1, 2, 3, 4], dtype=float)

    monthly = QuantileLongShortBacktester(
        quantile=0.25, transaction_cost_bps=20.0, rebalance_frequency=1
    ).evaluate(frame, predictions)
    buy_and_hold = QuantileLongShortBacktester(
        quantile=0.25, transaction_cost_bps=20.0, rebalance_frequency=3
    ).evaluate(frame, predictions)

    assert buy_and_hold["long_only_average_turnover"] < monthly[
        "long_only_average_turnover"
    ]
    assert buy_and_hold["long_only_cumulative_return"] > monthly[
        "long_only_cumulative_return"
    ]

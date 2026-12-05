"""Cross-sectional prediction and portfolio evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def rank_ic_by_date(
    frame: pd.DataFrame,
    predictions: np.ndarray,
    date_column: str = "date",
    target_column: str = "target",
) -> pd.Series:
    if len(frame) != len(predictions):
        raise ValueError("prediction length does not match evaluation frame")
    scored = frame[[date_column, target_column]].copy()
    scored["prediction"] = np.asarray(predictions, dtype=float)

    def correlation(group: pd.DataFrame) -> float:
        if group["prediction"].nunique() < 2 or group[target_column].nunique() < 2:
            return 0.0
        return float(group["prediction"].rank().corr(group[target_column].rank()))

    values = {
        date: correlation(group)
        for date, group in scored.groupby(date_column, sort=True)
    }
    return pd.Series(values, dtype=float)


def top_quantile_long_only_rewards(
    frame: pd.DataFrame,
    predictions: np.ndarray,
    date_column: str = "date",
    target_column: str = "target",
    quantile: float = 0.1,
) -> pd.Series:
    """Return per-date long-only top-quantile realized rewards for selection."""

    if not 0 < quantile < 1:
        raise ValueError("quantile must be in (0, 1)")
    if len(frame) != len(predictions):
        raise ValueError("prediction length does not match evaluation frame")
    scored = frame[[date_column, target_column]].copy()
    scored["prediction"] = np.asarray(predictions, dtype=float)
    values: dict[object, float] = {}
    for date, group in scored.groupby(date_column, sort=True):
        count = max(1, int(len(group) * quantile))
        selected = group.nlargest(count, "prediction")
        values[date] = float(selected[target_column].mean())
    return pd.Series(values, dtype=float)


@dataclass(slots=True)
class QuantileLongShortBacktester:
    quantile: float = 0.2
    transaction_cost_bps: float = 5.0
    annualization: int = 252
    rebalance_frequency: int = 1

    def __post_init__(self) -> None:
        if not 0 < self.quantile < 0.5:
            raise ValueError("quantile must be in (0, 0.5)")
        if self.transaction_cost_bps < 0:
            raise ValueError("transaction_cost_bps must be non-negative")
        if self.rebalance_frequency <= 0:
            raise ValueError("rebalance_frequency must be positive")

    def evaluate(
        self,
        frame: pd.DataFrame,
        predictions: np.ndarray,
        date_column: str = "date",
        asset_column: str = "asset",
        target_column: str = "target",
        benchmark_column: str | None = None,
    ) -> dict[str, float]:
        metrics, _ = self.evaluate_with_trace(
            frame,
            predictions,
            date_column,
            asset_column,
            target_column,
            benchmark_column,
        )
        return metrics

    def evaluate_with_trace(
        self,
        frame: pd.DataFrame,
        predictions: np.ndarray,
        date_column: str = "date",
        asset_column: str = "asset",
        target_column: str = "target",
        benchmark_column: str | None = None,
    ) -> tuple[dict[str, float], dict[str, list[float] | list[str]]]:
        """Evaluate a portfolio and retain a serializable per-period audit trace."""

        if len(frame) != len(predictions):
            raise ValueError("prediction length does not match backtest frame")
        columns = [date_column, asset_column, target_column]
        if benchmark_column is not None:
            columns.append(benchmark_column)
        scored = frame[columns].copy()
        scored["prediction"] = np.asarray(predictions, dtype=float)
        previous_weights = pd.Series(dtype=float)
        previous_long_only_weights = pd.Series(dtype=float)
        previous_benchmark_weights = pd.Series(dtype=float)
        daily_returns: list[float] = []
        turnovers: list[float] = []
        long_only_returns: list[float] = []
        long_only_turnovers: list[float] = []
        benchmark_returns: list[float] = []
        benchmark_turnovers: list[float] = []
        dates: list[str] = []

        for period_index, (date, group) in enumerate(
            scored.groupby(date_column, sort=True)
        ):
            dates.append(str(date))
            group = group.sort_values("prediction")
            count = max(1, int(len(group) * self.quantile))
            asset_index = group[asset_column].astype(str)
            should_rebalance = (
                period_index == 0 or period_index % self.rebalance_frequency == 0
            )
            if should_rebalance:
                weights = pd.Series(0.0, index=asset_index)
                weights.loc[group.iloc[:count][asset_column].astype(str)] = -0.5 / count
                weights.loc[group.iloc[-count:][asset_column].astype(str)] = 0.5 / count
                long_only_weights = pd.Series(0.0, index=asset_index)
                long_only_weights.loc[
                    group.iloc[-count:][asset_column].astype(str)
                ] = 1.0 / count
                benchmark_weights = pd.Series(1.0 / len(group), index=asset_index)
            else:
                weights = previous_weights.reindex(asset_index, fill_value=0.0)
                long_only_weights = previous_long_only_weights.reindex(
                    asset_index, fill_value=0.0
                )
                benchmark_weights = previous_benchmark_weights.reindex(
                    asset_index, fill_value=0.0
                )
            aligned = weights.index.union(previous_weights.index)
            turnover = float(
                (
                    weights.reindex(aligned, fill_value=0.0)
                    - previous_weights.reindex(aligned, fill_value=0.0)
                ).abs().sum()
            )
            gross = float(
                np.dot(
                    weights.reindex(asset_index).to_numpy(),
                    group[target_column].to_numpy(),
                )
            )
            cost = turnover * self.transaction_cost_bps / 10_000.0
            long_only_aligned = long_only_weights.index.union(
                previous_long_only_weights.index
            )
            long_only_turnover = float(
                (
                    long_only_weights.reindex(long_only_aligned, fill_value=0.0)
                    - previous_long_only_weights.reindex(
                        long_only_aligned, fill_value=0.0
                    )
                ).abs().sum()
            )
            benchmark_aligned = benchmark_weights.index.union(
                previous_benchmark_weights.index
            )
            benchmark_turnover = float(
                (
                    benchmark_weights.reindex(benchmark_aligned, fill_value=0.0)
                    - previous_benchmark_weights.reindex(
                        benchmark_aligned, fill_value=0.0
                    )
                ).abs().sum()
            )
            target = group[target_column].to_numpy()
            long_only_gross = float(
                np.dot(
                    long_only_weights.reindex(asset_index).to_numpy(),
                    target,
                )
            )
            benchmark_gross = (
                float(group[benchmark_column].iloc[0])
                if benchmark_column is not None
                else float(
                    np.dot(
                        benchmark_weights.reindex(
                            asset_index
                        ).to_numpy(),
                        target,
                    )
                )
            )
            daily_returns.append(gross - cost)
            turnovers.append(turnover)
            long_only_returns.append(
                long_only_gross
                - long_only_turnover * self.transaction_cost_bps / 10_000.0
            )
            benchmark_returns.append(
                benchmark_gross
                if benchmark_column is not None
                else benchmark_gross
                - benchmark_turnover * self.transaction_cost_bps / 10_000.0
            )
            long_only_turnovers.append(long_only_turnover)
            benchmark_turnovers.append(benchmark_turnover)
            asset_returns = pd.Series(target, index=asset_index)
            long_short_denominator = max(1.0 + gross, 1e-12)
            long_only_denominator = max(1.0 + long_only_gross, 1e-12)
            previous_weights = (
                weights * (1.0 + asset_returns) / long_short_denominator
            )
            previous_long_only_weights = (
                long_only_weights * (1.0 + asset_returns) / long_only_denominator
            )
            if benchmark_column is None:
                benchmark_denominator = max(1.0 + benchmark_gross, 1e-12)
                previous_benchmark_weights = (
                    benchmark_weights
                    * (1.0 + asset_returns)
                    / benchmark_denominator
                )
            else:
                previous_benchmark_weights = benchmark_weights

        returns = np.asarray(daily_returns, dtype=float)
        if returns.size == 0:
            raise ValueError("backtest produced no returns")
        long_only = np.asarray(long_only_returns, dtype=float)
        benchmark = np.asarray(benchmark_returns, dtype=float)
        active = long_only - benchmark

        def metrics(values: np.ndarray) -> dict[str, float]:
            wealth = np.cumprod(1.0 + values)
            running_peak = np.maximum.accumulate(wealth)
            drawdown = wealth / running_peak - 1.0
            volatility = float(values.std(ddof=1)) if values.size > 1 else 0.0
            return {
                "cumulative": float(wealth[-1] - 1.0),
                "annualized_return": float(values.mean() * self.annualization),
                "annualized_volatility": float(
                    volatility * np.sqrt(self.annualization)
                ),
                "sharpe": (
                    float(values.mean() / volatility * np.sqrt(self.annualization))
                    if volatility > 0
                    else 0.0
                ),
                "max_drawdown": float(drawdown.min()),
            }

        long_short_metrics = metrics(returns)
        long_only_metrics = metrics(long_only)
        benchmark_metrics = metrics(benchmark)
        active_volatility = float(active.std(ddof=1)) if active.size > 1 else 0.0
        information_ratio = (
            float(active.mean() / active_volatility * np.sqrt(self.annualization))
            if active_volatility > 0
            else 0.0
        )
        benchmark_variance = float(np.var(benchmark, ddof=1)) if len(benchmark) > 1 else 0.0
        market_beta = (
            float(np.cov(long_only, benchmark, ddof=1)[0, 1] / benchmark_variance)
            if benchmark_variance > 0
            else 0.0
        )
        daily_alpha = float(long_only.mean() - market_beta * benchmark.mean())
        result = {
            "cumulative_return": long_short_metrics["cumulative"],
            "annualized_return": long_short_metrics["annualized_return"],
            "annualized_volatility": long_short_metrics["annualized_volatility"],
            "sharpe": long_short_metrics["sharpe"],
            "max_drawdown": long_short_metrics["max_drawdown"],
            "average_turnover": float(np.mean(turnovers)),
            "long_only_cumulative_return": long_only_metrics["cumulative"],
            "long_only_annualized_return": long_only_metrics["annualized_return"],
            "long_only_sharpe": long_only_metrics["sharpe"],
            "long_only_max_drawdown": long_only_metrics["max_drawdown"],
            "long_only_average_turnover": float(np.mean(long_only_turnovers)),
            "benchmark_cumulative_return": benchmark_metrics["cumulative"],
            "benchmark_annualized_return": benchmark_metrics["annualized_return"],
            "benchmark_sharpe": benchmark_metrics["sharpe"],
            "benchmark_max_drawdown": benchmark_metrics["max_drawdown"],
            "benchmark_average_turnover": float(np.mean(benchmark_turnovers)),
            "active_cumulative_return": float(
                np.cumprod(1.0 + active)[-1] - 1.0
            ),
            "annualized_active_return": float(active.mean() * self.annualization),
            "information_ratio": information_ratio,
            "market_beta": market_beta,
            "annualized_alpha": daily_alpha * self.annualization,
            "observations": float(returns.size),
        }
        trace: dict[str, list[float] | list[str]] = {
            "dates": dates,
            "long_short_returns": returns.tolist(),
            "long_only_returns": long_only.tolist(),
            "benchmark_returns": benchmark.tolist(),
            "active_returns": active.tolist(),
            "long_short_turnover": turnovers,
            "long_only_turnover": long_only_turnovers,
            "benchmark_turnover": benchmark_turnovers,
        }
        return result, trace


def prediction_metrics(
    frame: pd.DataFrame,
    predictions: np.ndarray,
    date_column: str = "date",
    target_column: str = "target",
    annualization: int = 252,
) -> dict[str, float]:
    daily_ic = rank_ic_by_date(frame, predictions, date_column, target_column)
    standard_deviation = float(daily_ic.std(ddof=1)) if len(daily_ic) > 1 else 0.0
    return {
        "rank_ic_mean": float(daily_ic.mean()),
        "rank_ic_std": standard_deviation,
        "rank_ic_ir": (
            float(daily_ic.mean() / standard_deviation * np.sqrt(annualization))
            if standard_deviation > 0
            else 0.0
        ),
    }

"""Data providers and leakage-safe temporal splitting."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from io import BytesIO, StringIO
from typing import Any
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from tacit_agent.contracts import PanelData, TemporalSplit


class CSVPanelProvider:
    """Load any point-in-time panel whose column contract is configured."""

    def __init__(
        self,
        path: str,
        feature_columns: list[str],
        date_column: str = "date",
        asset_column: str = "asset",
        target_column: str = "target",
        context_column: str = "context",
        benchmark_column: str | None = None,
        read_csv_params: dict[str, Any] | None = None,
    ) -> None:
        self.path = path
        self.feature_columns = tuple(feature_columns)
        self.date_column = date_column
        self.asset_column = asset_column
        self.target_column = target_column
        self.context_column = context_column
        self.benchmark_column = benchmark_column
        self.read_csv_params = read_csv_params or {}

    def load(self) -> PanelData:
        source = Path(self.path)
        if not source.exists():
            raise FileNotFoundError(source)
        frame = pd.read_csv(source, **self.read_csv_params)
        frame[self.date_column] = pd.to_datetime(frame[self.date_column])
        panel = PanelData(
            frame=frame,
            feature_columns=self.feature_columns,
            date_column=self.date_column,
            asset_column=self.asset_column,
            target_column=self.target_column,
            context_column=self.context_column,
            benchmark_column=self.benchmark_column,
            metadata={"provider": type(self).__name__, "source": str(source.resolve())},
        )
        panel.validate()
        return panel


class French25MonthlyProvider:
    """Build a point-in-time panel from official French 25 portfolios and factors."""

    def __init__(
        self,
        portfolio_url: str,
        factors_url: str,
        cache_dir: str,
        start_date: str = "1970-01-01",
        end_date: str | None = None,
        weighting: str = "value",
        primary_rank_feature: str = "size_rank",
        secondary_rank_feature: str = "bm_rank",
        context_mode: str = "trend_vol",
    ) -> None:
        if context_mode not in {"trend_vol", "trend", "vol"}:
            raise ValueError(
                "context_mode must be one of: trend_vol, trend, vol"
            )
        self.portfolio_url = portfolio_url
        self.factors_url = factors_url
        self.cache_dir = Path(cache_dir)
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date) if end_date else None
        self.weighting = weighting
        self.primary_rank_feature = primary_rank_feature
        self.secondary_rank_feature = secondary_rank_feature
        self.context_mode = context_mode

    def _download(self, url: str, filename: str) -> bytes:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        url_fingerprint = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
        destination = self.cache_dir / f"{url_fingerprint}__{filename}"
        if destination.exists():
            return destination.read_bytes()
        content = urlopen(url, timeout=120).read()
        destination.write_bytes(content)
        return content

    @staticmethod
    def _zip_text(content: bytes) -> str:
        with ZipFile(BytesIO(content)) as archive:
            names = archive.namelist()
            if len(names) != 1:
                raise ValueError("expected one CSV file in French library archive")
            return archive.read(names[0]).decode("latin-1")

    @staticmethod
    def _monthly_table(text: str, marker: str | None = None) -> pd.DataFrame:
        lines = text.splitlines()
        if marker is None:
            header_index = next(
                index
                for index, line in enumerate(lines)
                if line.startswith(",Mkt-RF")
            )
        else:
            marker_index = next(
                index for index, line in enumerate(lines) if marker in line
            )
            header_index = marker_index + 1
        selected = [lines[header_index]]
        for line in lines[header_index + 1 :]:
            first = line.split(",", 1)[0].strip()
            if len(first) != 6 or not first.isdigit():
                break
            selected.append(line)
        frame = pd.read_csv(StringIO("\n".join(selected)))
        first_column = frame.columns[0]
        frame = frame.rename(columns={first_column: "yyyymm"})
        frame["date"] = pd.to_datetime(
            frame["yyyymm"].astype(str), format="%Y%m"
        ) + pd.offsets.MonthEnd(0)
        return frame.drop(columns=["yyyymm"])

    @staticmethod
    def _portfolio_coordinates(columns: list[str]) -> dict[str, tuple[int, int]]:
        return {
            column: (index // 5 + 1, index % 5 + 1)
            for index, column in enumerate(columns)
        }

    def load(self) -> PanelData:
        portfolio_text = self._zip_text(
            self._download(self.portfolio_url, "french25.zip")
        )
        factor_text = self._zip_text(self._download(self.factors_url, "factors.zip"))
        marker = (
            "Average Value Weighted Returns -- Monthly"
            if self.weighting == "value"
            else "Average Equal Weighted Returns -- Monthly"
        )
        portfolios = self._monthly_table(portfolio_text, marker)
        factors = self._monthly_table(factor_text)
        asset_columns = [column for column in portfolios.columns if column != "date"]
        portfolios[asset_columns] = portfolios[asset_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        portfolios[asset_columns] = portfolios[asset_columns].replace(
            [-99.99, -999.0], np.nan
        ) / 100.0
        factor_columns = [column for column in factors.columns if column != "date"]
        factors[factor_columns] = factors[factor_columns].apply(
            pd.to_numeric, errors="coerce"
        ) / 100.0
        merged = portfolios.merge(factors, on="date", how="inner").sort_values("date")
        merged["market_return"] = merged["Mkt-RF"] + merged["RF"]
        merged["market_trend_12"] = merged["market_return"].rolling(12).mean()
        merged["market_vol_12"] = merged["market_return"].rolling(12).std()
        merged["vol_threshold"] = (
            merged["market_vol_12"].expanding(min_periods=24).median().shift(1)
        )
        merged["trend_regime"] = np.where(
            merged["market_trend_12"] >= 0, "bull", "bear"
        )
        merged["vol_regime"] = np.where(
            merged["market_vol_12"] >= merged["vol_threshold"], "high-vol", "low-vol"
        )
        if self.context_mode == "trend_vol":
            merged["context"] = (
                merged["trend_regime"] + "__" + merged["vol_regime"]
            )
        elif self.context_mode == "trend":
            merged["context"] = merged["trend_regime"]
        elif self.context_mode == "vol":
            merged["context"] = merged["vol_regime"]

        coordinates = self._portfolio_coordinates(asset_columns)
        records: list[pd.DataFrame] = []
        for asset in asset_columns:
            returns = merged[asset]
            size_rank, secondary_rank = coordinates[asset]
            frame = pd.DataFrame(
                {
                    "date": merged["date"],
                    "asset": asset,
                    "context": merged["context"],
                    "return_1m": returns,
                    "momentum_3m": (1.0 + returns).rolling(3).apply(np.prod) - 1.0,
                    "momentum_12_2": (
                        (1.0 + returns.shift(1)).rolling(11).apply(np.prod) - 1.0
                    ),
                    "mean_return_6m": returns.rolling(6).mean(),
                    "volatility_6m": returns.rolling(6).std(),
                    self.primary_rank_feature: float(size_rank) / 5.0,
                    self.secondary_rank_feature: float(secondary_rank) / 5.0,
                    "market_trend_12": merged["market_trend_12"],
                    "market_vol_12": merged["market_vol_12"],
                    "smb": merged["SMB"],
                    "hml": merged["HML"],
                    "target": returns.shift(-1),
                    "benchmark_return": merged["market_return"].shift(-1),
                }
            )
            records.append(frame)
        panel_frame = pd.concat(records, ignore_index=True)
        panel_frame = panel_frame[
            (panel_frame["date"] >= self.start_date)
            & (
                True
                if self.end_date is None
                else panel_frame["date"] <= self.end_date
            )
        ].dropna()
        feature_columns = (
            "return_1m",
            "momentum_3m",
            "momentum_12_2",
            "mean_return_6m",
            "volatility_6m",
            self.primary_rank_feature,
            self.secondary_rank_feature,
            "market_trend_12",
            "market_vol_12",
            "smb",
            "hml",
        )
        panel = PanelData(
            frame=panel_frame.reset_index(drop=True),
            feature_columns=feature_columns,
            benchmark_column="benchmark_return",
            metadata={
                "provider": type(self).__name__,
                "portfolio_url": self.portfolio_url,
                "factors_url": self.factors_url,
                "weighting": self.weighting,
                "primary_rank_feature": self.primary_rank_feature,
                "secondary_rank_feature": self.secondary_rank_feature,
                "context_mode": self.context_mode,
            },
        )
        panel.validate()
        return panel


class SyntheticPanelProvider:
    """Generate configurable multi-context cross-sectional return panels.

    Signal equations are supplied in configuration. The provider deliberately
    exposes the context before the target is generated, making information-set
    assumptions explicit and testable.
    """

    def __init__(
        self,
        seed: int,
        periods: int,
        assets: int,
        feature_names: list[str],
        contexts: list[dict[str, Any]],
        start_date: str = "2018-01-01",
        noise_std: float = 0.02,
        context_persistence: float = 0.65,
        context_schedule: str = "markov",
        winsorize_target: float | None = 0.15,
    ) -> None:
        if periods < 30 or assets < 10:
            raise ValueError("synthetic panel needs at least 30 periods and 10 assets")
        if not feature_names or not contexts:
            raise ValueError("feature_names and contexts must not be empty")
        if not 0.0 <= context_persistence < 1.0:
            raise ValueError("context_persistence must be in [0, 1)")
        self.seed = seed
        self.periods = periods
        self.assets = assets
        self.feature_names = tuple(feature_names)
        self.contexts = tuple(contexts)
        self.start_date = start_date
        self.noise_std = noise_std
        self.context_persistence = context_persistence
        self.context_schedule = context_schedule
        self.winsorize_target = winsorize_target

    def _context_schedule(self, rng: np.random.Generator) -> list[dict[str, Any]]:
        probabilities = np.asarray(
            [float(item.get("probability", 1.0)) for item in self.contexts], dtype=float
        )
        probabilities = probabilities / probabilities.sum()
        if self.context_schedule == "balanced_blocks":
            schedule: list[dict[str, Any]] = []
            while len(schedule) < self.periods:
                block = list(self.contexts)
                rng.shuffle(block)
                schedule.extend(block)
            return schedule[: self.periods]
        if self.context_schedule != "markov":
            raise ValueError(f"unsupported context schedule: {self.context_schedule}")
        selected = int(rng.choice(len(self.contexts), p=probabilities))
        schedule: list[dict[str, Any]] = []
        for _ in range(self.periods):
            if rng.random() >= self.context_persistence:
                selected = int(rng.choice(len(self.contexts), p=probabilities))
            schedule.append(self.contexts[selected])
        return schedule

    @staticmethod
    def _term_value(
        term: dict[str, Any], features: dict[str, np.ndarray]
    ) -> np.ndarray:
        kind = term.get("type")
        coefficient = float(term.get("coefficient", 1.0))
        if kind == "linear":
            return coefficient * features[str(term["feature"])]
        if kind == "product":
            values = np.ones_like(next(iter(features.values())))
            for name in term["features"]:
                values = values * features[str(name)]
            return coefficient * values
        if kind == "hinge":
            values = features[str(term["feature"])]
            threshold = float(term.get("threshold", 0.0))
            side = term.get("side", "positive")
            if side == "positive":
                transformed = np.maximum(values - threshold, 0.0)
            elif side == "negative":
                transformed = np.maximum(threshold - values, 0.0)
            else:
                raise ValueError(f"unsupported hinge side: {side}")
            return coefficient * transformed
        if kind == "sine":
            values = features[str(term["feature"])]
            frequency = float(term.get("frequency", 1.0))
            return coefficient * np.sin(frequency * values)
        raise ValueError(f"unsupported synthetic signal term: {kind}")

    def load(self) -> PanelData:
        rng = np.random.default_rng(self.seed)
        dates = pd.bdate_range(self.start_date, periods=self.periods)
        schedule = self._context_schedule(rng)
        records: list[pd.DataFrame] = []

        for date, context in zip(dates, schedule, strict=True):
            feature_matrix = rng.normal(size=(self.assets, len(self.feature_names)))
            feature_map = {
                name: feature_matrix[:, index]
                for index, name in enumerate(self.feature_names)
            }
            signal = np.zeros(self.assets, dtype=float)
            for term in context.get("signal_terms", []):
                signal += self._term_value(term, feature_map)
            common_shock = rng.normal(scale=self.noise_std * 0.1)
            target = signal + common_shock + rng.normal(scale=self.noise_std, size=self.assets)
            if self.winsorize_target is not None:
                limit = abs(float(self.winsorize_target))
                target = np.clip(target, -limit, limit)

            frame = pd.DataFrame(feature_matrix, columns=self.feature_names)
            frame.insert(0, "asset", [f"asset-{index:04d}" for index in range(self.assets)])
            frame.insert(0, "date", date)
            frame["context"] = str(context["name"])
            frame["target"] = target
            records.append(frame)

        panel = PanelData(
            frame=pd.concat(records, ignore_index=True),
            feature_columns=self.feature_names,
            metadata={
                "provider": type(self).__name__,
                "seed": self.seed,
                "contexts": [str(item["name"]) for item in self.contexts],
            },
        )
        panel.validate()
        return panel


@dataclass(slots=True)
class RatioTemporalSplitter:
    """Split complete dates in chronological order."""

    train_fraction: float = 0.5
    validation_fraction: float = 0.25

    def split(self, panel: PanelData) -> TemporalSplit:
        if self.train_fraction <= 0 or self.validation_fraction <= 0:
            raise ValueError("split fractions must be positive")
        if self.train_fraction + self.validation_fraction >= 1:
            raise ValueError("train and validation fractions must leave a test set")
        dates = np.asarray(sorted(panel.frame[panel.date_column].unique()))
        train_end = max(1, int(len(dates) * self.train_fraction))
        validation_end = max(train_end + 1, int(len(dates) * (
            self.train_fraction + self.validation_fraction
        )))
        if validation_end >= len(dates):
            raise ValueError("not enough dates for requested split")

        train_dates = set(dates[:train_end])
        validation_dates = set(dates[train_end:validation_end])
        test_dates = set(dates[validation_end:])
        split = TemporalSplit(
            train=panel.frame[panel.frame[panel.date_column].isin(train_dates)].copy(),
            validation=panel.frame[
                panel.frame[panel.date_column].isin(validation_dates)
            ].copy(),
            test=panel.frame[panel.frame[panel.date_column].isin(test_dates)].copy(),
            date_column=panel.date_column,
        )
        split.validate()
        return split

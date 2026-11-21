"""Honesty benchmarks: random walk and drift."""

from __future__ import annotations

import numpy as np
import pandas as pd

from finforecast.models.base import Forecaster


class RandomWalkForecaster(Forecaster):
    """Forecast a zero log return (price stays at the last close)."""

    name = "naive"

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        series_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> RandomWalkForecaster:
        self.feature_names_ = list(X_train.columns)
        self.n_train_ = int(len(X_train))
        self.train_end_ = X_train.index.max().strftime("%Y-%m-%d") if len(X_train) else None
        # Residual of a zero forecast is simply the realised return.
        self._set_residuals(y_train, np.zeros(len(y_train)))
        self.train_dispersion_ = float(np.nanstd(np.asarray(y_train, dtype=float)))
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame, series: pd.Series) -> np.ndarray:
        return np.zeros(len(X), dtype=float)


class DriftForecaster(Forecaster):
    """Forecast the rolling mean of recent log returns (a drift term)."""

    name = "drift"

    def __init__(self, window: int = 63, seed: int = 7) -> None:
        super().__init__(seed=seed)
        self.window = int(window)

    def _drift(self, series: pd.Series) -> pd.Series:
        # Includes the return observed at t, which is known at the close of t.
        return series.rolling(self.window, min_periods=max(5, self.window // 4)).mean()

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        series_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> DriftForecaster:
        self.feature_names_ = list(X_train.columns)
        self.n_train_ = int(len(X_train))
        self.train_end_ = X_train.index.max().strftime("%Y-%m-%d") if len(X_train) else None
        drift = self._drift(series_train).reindex(X_train.index).fillna(float(series_train.mean()))
        self._set_residuals(y_train, drift.to_numpy())
        self._drift_train_ = drift
        self.train_dispersion_ = float(np.nanstd(drift.to_numpy()))
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame, series: pd.Series) -> np.ndarray:
        drift = self._drift(series).reindex(X.index)
        fallback = float(np.nanmean(self._drift_train_)) if len(self._drift_train_) else 0.0
        return drift.fillna(fallback).to_numpy(dtype=float)

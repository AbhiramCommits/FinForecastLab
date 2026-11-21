"""Common forecasting interface.

All models implement the same minimal contract::

    model.fit(X_train, y_train, series_train, X_val=None, y_val=None)
    point = model.predict(X, series)
    point, lower, upper = model.predict_interval(X, series, alpha=0.9)

``X`` always holds *raw* (unscaled) point-in-time features; models that need
scaling fit their own scaler on the training rows only.  ``series`` is the
daily log-return history, aligned to a superset of ``X.index``; it is used by
the time-series models (naive drift, ARIMA) that do not consume ``X``.
"""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from finforecast.models.calibration import empirical_interval


class Forecaster(ABC):
    """Abstract base class for every forecaster."""

    name: str = "base"

    def __init__(self, seed: int = 7) -> None:
        self.seed = int(seed)
        self.residuals_: np.ndarray = np.array([], dtype=float)
        self.feature_names_: list[str] = []
        self.n_train_: int = 0
        self.fitted_: bool = False

    # -- required ---------------------------------------------------------
    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        series_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> Forecaster:
        """Fit on a training fold; validation rows are for tuning only."""

    @abstractmethod
    def predict(self, X: pd.DataFrame, series: pd.Series) -> np.ndarray:
        """Return point forecasts of the horizon log return for each X row."""

    # -- uncertainty ------------------------------------------------------
    def predict_interval(
        self,
        X: pd.DataFrame,
        series: pd.Series,
        alpha: float = 0.9,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Point forecast plus an empirical residual-quantile interval.

        ``alpha`` is the nominal coverage (0.9 -> 90% interval).
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        point = np.asarray(self.predict(X, series), dtype=float).reshape(-1)
        if len(self.residuals_) >= 10:
            lo, hi = empirical_interval(self.residuals_, alpha)
        else:  # pragma: no cover - defensive, all models set residuals
            sigma = float(np.float64(0.01))
            z = float(norm.ppf(1.0 - (1.0 - alpha) / 2.0))
            lo, hi = -z * sigma, z * sigma
        lower = np.minimum(point + lo, point)
        upper = np.maximum(point + hi, point)
        return point, lower, upper

    # -- bookkeeping ------------------------------------------------------
    def _set_residuals(self, y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> None:
        y = np.asarray(y_true, dtype=float).reshape(-1)
        p = np.asarray(y_pred, dtype=float).reshape(-1)
        mask = np.isfinite(y) & np.isfinite(p)
        self.residuals_ = y[mask] - p[mask]

    def metadata(self) -> dict:
        return {
            "name": self.name,
            "seed": self.seed,
            "n_train": int(self.n_train_),
            "n_features": len(self.feature_names_),
            "train_end": getattr(self, "train_end_", None),
            "residual_std": float(np.std(self.residuals_)) if len(self.residuals_) else None,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Forecaster:
        with open(path, "rb") as fh:
            model = pickle.load(fh)
        if not isinstance(model, cls):
            raise TypeError(f"artifact {path} holds {type(model).__name__}, expected {cls.__name__}")
        return model

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}(name={self.name!r}, fitted={self.fitted_})"

"""ARIMA / SARIMAX baseline on log returns."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from finforecast.config import Config
from finforecast.models.base import Forecaster
from finforecast.utils.logging import get_logger

logger = get_logger(__name__)


class ARIMAForecaster(Forecaster):
    """SARIMAX(p, d, q) whose order is chosen by AIC on the training slice.

    The order is selected once per walk-forward fold, then the model is
    *refit* (not re-selected) on each step.  One-step forecasts are produced
    by appending realised returns as they become available, so no future data
    enters the filter.
    """

    name = "arima"

    def __init__(self, config: Config | None = None, seed: int = 7) -> None:
        super().__init__(seed=seed)
        self.config = config or Config()
        self.order_: tuple[int, int, int] = (1, 0, 0)
        self.result_ = None
        self.aic_: float | None = None
        self.selection_table_: list[dict] = []
        self._train_index_: pd.DatetimeIndex | None = None

    # ------------------------------------------------------------------
    def _candidate_orders(self):
        return itertools.product(
            range(self.config.arima_max_p + 1),
            range(self.config.arima_max_d + 1),
            range(self.config.arima_max_q + 1),
        )

    def _fit_order(self, y: np.ndarray, order: tuple[int, int, int], maxiter: int = 100):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                y,
                order=order,
                trend="c",
                enforce_stationarity=True,
                enforce_invertibility=True,
            )
            return model.fit(disp=False, maxiter=maxiter)

    def _select_order(self, y: pd.Series) -> tuple[int, int, int]:
        # AIC selection is allowed to look at *training* data only.  A suffix
        # of at most 1500 observations keeps the grid affordable.
        sample = y.dropna().to_numpy()[-1000:]
        best_order: tuple[int, int, int] = (0, 0, 0)
        best_aic = np.inf
        self.selection_table_ = []
        for order in self._candidate_orders():
            try:
                res = self._fit_order(sample, order, maxiter=40)
                aic = float(res.aic)
                self.selection_table_.append({"order": list(order), "aic": aic})
                if np.isfinite(aic) and aic < best_aic:
                    best_aic, best_order = aic, order
            except Exception as exc:  # pragma: no cover - numerical failures
                self.selection_table_.append({"order": list(order), "error": type(exc).__name__})
        if not np.isfinite(best_aic):
            best_order = (0, 0, 0)
        return best_order

    # ------------------------------------------------------------------
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        series_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> ARIMAForecaster:
        self.feature_names_ = list(X_train.columns)
        self.n_train_ = int(len(X_train))
        self.train_end_ = X_train.index.max().strftime("%Y-%m-%d")
        returns = series_train.dropna().astype(float)
        if len(returns) < 50:
            raise ValueError("ARIMAForecaster needs at least 50 training returns")

        self.order_ = self._select_order(returns)
        self.result_ = self._fit_order(returns.to_numpy(), self.order_, maxiter=150)
        self.aic_ = float(self.result_.aic)
        self._train_index_ = returns.index

        # In-sample residual quantiles for interval calibration.
        fitted = np.asarray(self.result_.fittedvalues, dtype=float)
        self._set_residuals(returns.to_numpy()[-len(fitted) :], fitted)
        self.train_dispersion_ = float(np.nanstd(fitted))
        self.fitted_ = True
        return self

    # ------------------------------------------------------------------
    def _forecast_many(
        self,
        X: pd.DataFrame,
        series: pd.Series,
        alphas: tuple[float, ...],
    ) -> dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self.result_ is None:
            raise RuntimeError("ARIMAForecaster is not fitted")
        res = self.result_
        current_end = self._train_index_[-1]
        means: list[float] = []
        bounds: dict[float, tuple[list[float], list[float]]] = {
            float(a): ([], []) for a in alphas
        }

        for date in X.index:
            new_obs = series.loc[(series.index > current_end) & (series.index <= date)].dropna()
            if len(new_obs):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = res.append(new_obs.to_numpy(dtype=float), refit=False)
                current_end = new_obs.index[-1]
            forecast = res.get_forecast(steps=self.config.horizon)
            mean = np.asarray(forecast.predicted_mean, dtype=float)
            means.append(float(mean[-1]))
            for alpha in alphas:
                # statsmodels takes the *significance* level.
                ci = np.asarray(forecast.conf_int(alpha=1.0 - float(alpha)), dtype=float)
                bounds[float(alpha)][0].append(float(ci[-1, 0]))
                bounds[float(alpha)][1].append(float(ci[-1, 1]))

        point = np.asarray(means, dtype=float)
        return {
            float(alpha): (
                point,
                np.asarray(bounds[float(alpha)][0], dtype=float),
                np.asarray(bounds[float(alpha)][1], dtype=float),
            )
            for alpha in alphas
        }

    def predict(self, X: pd.DataFrame, series: pd.Series) -> np.ndarray:
        return self._forecast_many(X, series, (0.9,))[0.9][0]

    def predict_interval(
        self,
        X: pd.DataFrame,
        series: pd.Series,
        alpha: float = 0.9,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # SARIMAX's own forecast intervals (alpha is significance there, so we
        # convert nominal coverage -> significance inside _forecast_many).
        return self._forecast_many(X, series, (alpha,))[float(alpha)]

    def predict_intervals(
        self,
        X: pd.DataFrame,
        series: pd.Series,
        alphas: tuple[float, ...] = (0.8, 0.95),
    ) -> dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return self._forecast_many(X, series, alphas)

    def metadata(self) -> dict:
        meta = super().metadata()
        meta.update({"order": list(self.order_), "aic": self.aic_})
        return meta

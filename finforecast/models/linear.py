"""Ridge regression on engineered features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from finforecast.config import Config
from finforecast.features.build import normalize_apply, normalize_fit
from finforecast.models.base import Forecaster


class RidgeForecaster(Forecaster):
    """L2-regularised linear model; ``alpha`` tuned on the validation slice."""

    name = "ridge"

    def __init__(self, config: Config | None = None, seed: int = 7) -> None:
        super().__init__(seed=seed)
        self.config = config or Config()
        self.alphas = tuple(self.config.ridge_alphas)
        self.alpha_: float = 1.0
        self.scaler_ = None
        self.model_: Ridge | None = None
        self.val_mse_: float | None = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        series_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> RidgeForecaster:
        if len(X_train) == 0:
            raise ValueError("RidgeForecaster needs non-empty training data")
        self.feature_names_ = list(X_train.columns)
        self.n_train_ = int(len(X_train))
        self.train_end_ = X_train.index.max().strftime("%Y-%m-%d")
        self.scaler_ = normalize_fit(X_train)
        Xtr = normalize_apply(self.scaler_, X_train).to_numpy()
        ytr = np.asarray(y_train, dtype=float)

        best_alpha = self.alphas[0]
        best_mse = np.inf
        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        if has_val:
            Xv = normalize_apply(self.scaler_, X_val).to_numpy()
            yv = np.asarray(y_val, dtype=float)
            for alpha in self.alphas:
                candidate = Ridge(alpha=alpha, random_state=self.seed).fit(Xtr, ytr)
                mse = float(np.mean((yv - candidate.predict(Xv)) ** 2))
                if mse < best_mse:
                    best_mse, best_alpha = mse, alpha
        self.alpha_ = float(best_alpha)
        self.val_mse_ = None if not np.isfinite(best_mse) else float(best_mse)

        # Refit the selected alpha on train + validation (validation labels may
        # be used for model selection; they are never part of the test block).
        if has_val:
            X_fit = np.vstack([Xtr, normalize_apply(self.scaler_, X_val).to_numpy()])
            y_fit = np.concatenate([ytr, np.asarray(y_val, dtype=float)])
        else:
            X_fit, y_fit = Xtr, ytr
        self.model_ = Ridge(alpha=self.alpha_, random_state=self.seed).fit(X_fit, y_fit)

        resid_on = X_val if has_val else X_train
        resid_y = y_val if has_val else y_train
        self._set_residuals(resid_y, self.predict(resid_on, series_train))
        self.train_dispersion_ = float(np.nanstd(self.predict(X_train, series_train)))
        self.fitted_ = True
        return self

    def predict(self, X: pd.DataFrame, series: pd.Series) -> np.ndarray:
        if self.model_ is None or self.scaler_ is None:
            raise RuntimeError("RidgeForecaster is not fitted")
        Xs = normalize_apply(self.scaler_, X[self.feature_names_])
        return np.asarray(self.model_.predict(Xs.to_numpy()), dtype=float).reshape(-1)

    def metadata(self) -> dict:
        meta = super().metadata()
        meta.update({"alpha": self.alpha_, "val_mse": self.val_mse_})
        return meta

"""Prediction service: artifact loading, feature construction and inference."""

from __future__ import annotations

import json
import pickle
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from finforecast.config import Config
from finforecast.features.build import make_features
from finforecast.features.preprocess import clean_series
from finforecast.models.base import Forecaster
from finforecast.models.lstm import LSTMForecaster
from finforecast.utils.logging import get_logger

logger = get_logger(__name__)

MIN_HISTORY = 90


class ModelNotFoundError(KeyError):
    """Requested symbol/model is not loaded."""


class InvalidRequestError(ValueError):
    """Request cannot be served (unknown feature contract, short history...)."""


class ModelService:
    """Lazy, thread-safe in-memory registry of exported forecasters."""

    def __init__(
        self,
        config: Config | None = None,
        models_dir: str | Path | None = None,
        raw_dir: str | Path | None = None,
        results_dir: str | Path | None = None,
        autoload: bool = True,
    ) -> None:
        self.config = config or Config()
        self.models_dir = Path(models_dir or self.config.models_dir)
        self.raw_dir = Path(raw_dir or self.config.raw_dir)
        self.results_dir = Path(results_dir or self.config.results_dir)
        self.models: dict[tuple[str, str], Forecaster] = {}
        self.metadata: dict[tuple[str, str], dict] = {}
        self._lock = threading.RLock()
        self._metrics_cache: tuple[float, pd.DataFrame | None] = (-1.0, None)
        if autoload:
            self.load_all()

    # ------------------------------------------------------------------
    def load_all(self) -> int:
        """Load every ``models/<SYMBOL>_<model>.json`` artifact found."""
        self.models.clear()
        self.metadata.clear()
        if not self.models_dir.exists():
            logger.warning("models directory %s does not exist", self.models_dir)
            return 0
        for meta_path in sorted(self.models_dir.glob("*_*.json")):
            try:
                meta = json.loads(meta_path.read_text())
                symbol = str(meta["symbol"]).upper()
                model_name = str(meta["model"]).lower()
                artifact = Path(meta["artifact"])
                if not artifact.is_absolute():
                    artifact = self.config.root / artifact
                if not artifact.exists():
                    artifact = self.models_dir / artifact.name
                if not artifact.exists():
                    raise FileNotFoundError(f"artifact missing for {symbol}/{model_name}")
                if model_name == "lstm":
                    model = LSTMForecaster.load(artifact, config=self.config)
                else:
                    with open(artifact, "rb") as fh:
                        model = pickle.load(fh)
                if not isinstance(model, Forecaster):
                    raise TypeError(f"{artifact} did not contain a Forecaster")
                self.models[(symbol, model_name)] = model
                self.metadata[(symbol, model_name)] = meta
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("failed to load %s: %s", meta_path.name, exc)
        if self.models:
            logger.info("loaded %d model artifacts from %s", len(self.models), self.models_dir)
        return len(self.models)

    def available(self) -> list[tuple[str, str]]:
        return sorted(self.models)

    def _artifact(self, symbol: str, model_name: str) -> tuple[Forecaster, dict]:
        key = (symbol.upper(), model_name.lower())
        if key not in self.models:
            raise ModelNotFoundError(
                f"no loaded model for symbol={key[0]} model={key[1]}; "
                f"available: {[f'{s}:{m}' for s, m in self.available()]}"
            )
        return self.models[key], self.metadata[key]

    # ------------------------------------------------------------------
    def build_history(
        self,
        symbol: str,
        history: list | None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """Return ``(clean_frame, features, log_returns)`` for inference."""
        if history:
            rows = [point.ohlc() for point in history]
            raw = pd.DataFrame(rows).set_index("date").sort_index()
            raw.index = pd.DatetimeIndex(raw.index).normalize()
        else:
            path = self.raw_dir / f"{symbol.upper()}.csv"
            if not path.exists():
                raise InvalidRequestError(
                    f"no cached history for {symbol.upper()}; supply `history` in the request"
                )
            raw = pd.read_csv(path, parse_dates=["date"], index_col="date")

        if len(raw) < MIN_HISTORY:
            raise InvalidRequestError(
                f"need at least {MIN_HISTORY} observations, received {len(raw)}"
            )
        clean, _ = clean_series(raw, return_report=False)
        X, _ = make_features(clean, self.config)
        if len(X) == 0:
            raise InvalidRequestError("not enough history to build point-in-time features")
        return clean, X, clean["log_return"]

    def feature_contract(self, symbol: str, model_name: str) -> list[str]:
        _, meta = self._artifact(symbol, model_name)
        return list(meta.get("feature_names", []))

    # ------------------------------------------------------------------
    def predict_payload(
        self,
        symbol: str,
        model_name: str,
        horizon: int,
        alpha: float,
        history: list | None = None,
    ) -> dict:
        started = time.perf_counter()
        symbol = symbol.upper()
        model_name = model_name.lower()
        model, meta = self._artifact(symbol, model_name)

        trained_horizon = int(meta.get("horizon", self.config.horizon))
        if int(horizon) != trained_horizon:
            raise InvalidRequestError(
                f"model {model_name} was trained for horizon={trained_horizon}, "
                f"requested {horizon}"
            )

        clean, X, returns = self.build_history(symbol, history)
        expected = meta.get("feature_names") or list(X.columns)
        missing = sorted(set(expected) - set(X.columns))
        if missing:
            raise InvalidRequestError(f"missing required features: {missing[:5]}")
        X = X[expected]

        with self._lock:
            # Context must be contiguous with the prediction row; this matters
            # for the LSTM's lookback window and is a no-op for other models.
            if len(X) > 1:
                model.set_context(X.iloc[:-1])
            point, lower, upper = model.predict_interval(X.iloc[[-1]], returns, alpha=alpha)
        point_v, lower_v, upper_v = float(point[0]), float(lower[0]), float(upper[0])
        if not np.isfinite([point_v, lower_v, upper_v]).all():
            raise RuntimeError("model produced a non-finite forecast")

        last_close = float(clean["close"].iloc[-1])
        as_of = clean.index[-1].strftime("%Y-%m-%d")
        z = float(norm.ppf(0.5 + alpha / 2.0))
        sigma = (upper_v - lower_v) / (2.0 * z)
        threshold = float(self.config.signal_threshold)
        if point_v > threshold:
            signal = "long"
        elif point_v < -threshold:
            signal = "short"
        else:
            signal = "flat"

        return {
            "symbol": symbol,
            "model": model_name,
            "as_of": as_of,
            "horizon": int(horizon),
            "point_forecast_return": point_v,
            "point_forecast_price": last_close * float(np.exp(point_v)),
            "lower": lower_v,
            "upper": upper_v,
            "alpha": float(alpha),
            "sigma": float(sigma),
            "signal": signal,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
            "model_version": str(meta.get("version", "unknown")),
        }

    # ------------------------------------------------------------------
    def backtest_row(self, symbol: str, model_name: str) -> dict | None:
        path = self.results_dir / "backtest_metrics.csv"
        if not path.exists():
            return None
        mtime = path.stat().st_mtime
        if self._metrics_cache[1] is None or mtime != self._metrics_cache[0]:
            self._metrics_cache = (mtime, pd.read_csv(path))
        df = self._metrics_cache[1]
        row = df[(df["symbol"] == symbol.upper()) & (df["model"] == model_name.lower())]
        if row.empty:
            return None
        result = {}
        for key, value in row.iloc[0].to_dict().items():
            if isinstance(value, np.floating | float):
                result[key] = None if not np.isfinite(value) else float(value)
            elif isinstance(value, np.integer | int):
                result[key] = int(value)
            else:
                result[key] = value
        return result

    def model_infos(self) -> list[dict]:
        infos = []
        for (symbol, model_name), meta in sorted(self.metadata.items()):
            infos.append(
                {
                    "symbol": symbol,
                    "model": model_name,
                    "version": str(meta.get("version", "unknown")),
                    "train_rows": int(meta.get("train_rows", 0)),
                    "train_end": meta.get("train_end"),
                    "horizon": int(meta.get("horizon", self.config.horizon)),
                    "metrics": self.backtest_row(symbol, model_name),
                }
            )
        return infos

    def backtest_summary(self) -> dict:
        path = self.results_dir / "summary.json"
        if not path.exists():
            raise FileNotFoundError("results/summary.json not found; run experiments first")
        return json.loads(path.read_text())

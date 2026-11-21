"""Model registry."""

from __future__ import annotations

from finforecast.config import MODEL_NAMES, Config
from finforecast.models.arima import ARIMAForecaster
from finforecast.models.base import Forecaster
from finforecast.models.linear import RidgeForecaster
from finforecast.models.lstm import LSTMForecaster
from finforecast.models.naive import DriftForecaster, RandomWalkForecaster

_REGISTRY: dict[str, type[Forecaster]] = {
    "naive": RandomWalkForecaster,
    "drift": DriftForecaster,
    "ridge": RidgeForecaster,
    "arima": ARIMAForecaster,
    "lstm": LSTMForecaster,
}


def bootstrap_models(config: Config | None = None) -> tuple[str, ...]:
    return MODEL_NAMES


def build_model(name: str, config: Config | None = None, seed: int | None = None) -> Forecaster:
    """Instantiate a forecaster by registry name."""
    config = config or Config()
    key = name.lower().strip()
    if key not in _REGISTRY:
        raise KeyError(f"unknown model {name!r}; available: {sorted(_REGISTRY)}")
    cls = _REGISTRY[key]
    seed = config.seed if seed is None else seed
    if key in {"naive", "drift"}:
        return cls(seed=seed)
    return cls(config=config, seed=seed)


__all__ = ["MODEL_NAMES", "build_model", "bootstrap_models", "Forecaster"]

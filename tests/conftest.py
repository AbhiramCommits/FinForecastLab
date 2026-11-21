"""Shared pytest fixtures. Network access is disabled for the whole suite."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["FINFORECAST_OFFLINE"] = "1"

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from finforecast.api.main import create_app  # noqa: E402
from finforecast.api.service import ModelService  # noqa: E402
from finforecast.backtest.engine import run_backtest  # noqa: E402
from finforecast.config import MODEL_NAMES, Config  # noqa: E402
from finforecast.data.loader import generate_synthetic_series  # noqa: E402
from finforecast.features.build import make_features  # noqa: E402
from finforecast.features.preprocess import clean_series  # noqa: E402
from finforecast.models.export import export_symbol, write_registry  # noqa: E402


def tiny_config(root: Path, **overrides) -> Config:
    params = {
        "root": root,
        "tickers": ("SPY",),
        "seed": 11,
        "start": "2016-01-01",
        "end": "2019-12-31",
        "lookback": 10,
        "lstm_hidden": 8,
        "lstm_layers": 1,
        "lstm_dropout": 0.1,
        "lstm_epochs": 3,
        "lstm_patience": 2,
        "lstm_batch_size": 64,
        "mc_samples": 5,
        "initial_train": 300,
        "val_size": 80,
        "test_size": 100,
        "step": 100,
        "embargo": 1,
        "arima_max_p": 1,
        "arima_max_d": 0,
        "arima_max_q": 1,
        "ridge_alphas": (0.1, 1.0),
    }
    params.update(overrides)
    return Config(**params)


@pytest.fixture(scope="session")
def raw_series() -> pd.DataFrame:
    return generate_synthetic_series("SPY", "2016-01-01", "2019-12-31", seed=123)


@pytest.fixture(scope="session")
def clean_frame(raw_series) -> pd.DataFrame:
    clean, _ = clean_series(raw_series)
    return clean


@pytest.fixture(scope="session")
def feature_bundle(clean_frame) -> tuple[pd.DataFrame, pd.Series]:
    config = Config(root=Path.cwd(), lookback=10)
    X, y = make_features(clean_frame, config)
    return X, y


@pytest.fixture(scope="session")
def model_config(tmp_path_factory) -> Config:
    return tiny_config(tmp_path_factory.mktemp("model_project"))


@pytest.fixture(scope="session")
def model_slices(feature_bundle, clean_frame):
    X, y = feature_bundle
    series = clean_frame["log_return"].reindex(X.index)
    train = slice(0, 320)
    val = slice(320, 380)
    test = slice(380, 440)
    return X, y, series, train, val, test


@pytest.fixture(scope="session")
def api_bundle(tmp_path_factory):
    """A fully exported tiny model set + a TestClient backed by it."""
    root = tmp_path_factory.mktemp("api_project")
    config = tiny_config(root)

    raw = generate_synthetic_series("SPY", "2016-01-01", "2019-12-31", seed=11)
    raw.to_csv(config.raw_path("SPY"))
    clean, _ = clean_series(raw)
    X, y = make_features(clean, config)
    data = X.copy()
    data["target"] = y
    data["close"] = clean["close"].reindex(X.index)
    data["log_return"] = clean["log_return"].reindex(X.index)
    data.index.name = "date"
    data.to_parquet(config.processed_path("SPY"))

    for model_name in MODEL_NAMES:
        export_symbol("SPY", config, [model_name], val_size=80)
    write_registry(config, [])
    # A real one-fold backtest supplies the headline metrics served by /models.
    result = run_backtest("naive", "SPY", config, progress=False)
    row = result.metrics_row()
    row["symbol"] = "SPY"
    row["model"] = "naive"
    pd.DataFrame([row]).to_csv(config.results_dir / "backtest_metrics.csv", index=False)
    summary = {
        "folds": result.fold_count,
        "oos_days": result.oos_days,
        "embargo": 1,
        "wall_clock_s": round(result.wall_clock_s, 2),
        "best_by_metric": {"sharpe": {"model": "naive", "symbol": "SPY", "value": 0.0}},
    }
    (config.results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    service = ModelService(
        config=config,
        models_dir=config.models_dir,
        raw_dir=config.raw_dir,
        results_dir=config.results_dir,
    )
    app = create_app(service)
    client = TestClient(app)
    yield client, config, service
    client.close()


@pytest.fixture
def healthy_result(api_bundle):
    client, config, service = api_bundle
    return client

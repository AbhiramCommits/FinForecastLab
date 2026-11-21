"""FastAPI endpoint tests using an injected, tiny model service."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from finforecast.api.main import create_app
from finforecast.features.preprocess import clean_series


def _history(config, n: int = 120) -> list[dict]:
    raw = pd.read_csv(config.raw_path("SPY"), parse_dates=["date"], index_col="date")
    raw = raw.dropna().tail(n)
    return [
        {
            "date": str(idx.date()),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        }
        for idx, row in raw.iterrows()
    ]


def test_health(api_bundle):
    client, _, _ = api_bundle
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["n_loaded"] == 5
    assert "SPY:lstm" in body["loaded_models"]


def test_models_lists_artifacts_and_metrics(api_bundle):
    client, _, _ = api_bundle
    response = client.get("/models")
    assert response.status_code == 200
    models = response.json()["models"]
    assert len(models) == 5
    assert {m["model"] for m in models} == {"naive", "drift", "ridge", "arima", "lstm"}
    naive = next(m for m in models if m["model"] == "naive")
    assert naive["metrics"]["rmse"] > 0
    assert naive["horizon"] == 1


def test_predict_happy_path(api_bundle):
    client, config, _ = api_bundle
    response = client.post(
        "/predict", json={"symbol": "SPY", "model": "lstm", "horizon": 1, "alpha": 0.9}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["symbol"] == "SPY"
    assert body["model"] == "lstm"
    assert body["lower"] <= body["point_forecast_return"] <= body["upper"]
    assert body["point_forecast_price"] > 0
    assert body["alpha"] == 0.9
    assert body["sigma"] > 0
    assert body["signal"] in {"long", "short", "flat"}
    assert body["latency_ms"] >= 0
    assert body["model_version"].startswith("v1-")

    clean, _ = clean_series(pd.read_csv(config.raw_path("SPY"), parse_dates=["date"], index_col="date"))
    expected_price = float(clean["close"].iloc[-1]) * float(np.exp(body["point_forecast_return"]))
    assert body["point_forecast_price"] == pytest.approx(expected_price, rel=1e-12)


def test_predict_naive_is_flat(api_bundle):
    client, _, _ = api_bundle
    body = client.post("/predict", json={"symbol": "SPY", "model": "naive"}).json()
    assert body["point_forecast_return"] == 0.0
    assert body["signal"] == "flat"


def test_predict_with_supplied_history(api_bundle):
    client, config, _ = api_bundle
    payload = {
        "symbol": "SPY",
        "model": "ridge",
        "alpha": 0.8,
        "history": _history(config),
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["alpha"] == 0.8
    assert body["as_of"] == body["as_of"]
    assert body["lower"] <= body["upper"]


def test_predict_batch(api_bundle):
    client, _, _ = api_bundle
    payload = {
        "requests": [
            {"symbol": "SPY", "model": "naive"},
            {"symbol": "SPY", "model": "ridge", "alpha": 0.8},
            {"symbol": "SPY", "model": "arima", "alpha": 0.95},
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 3
    assert [r["model"] for r in results] == ["naive", "ridge", "arima"]


def test_backtest_summary(api_bundle):
    client, _, _ = api_bundle
    response = client.get("/backtest/summary")
    assert response.status_code == 200
    body = response.json()
    assert "folds" in body and "best_by_metric" in body


def test_unknown_symbol_returns_404(api_bundle):
    client, _, _ = api_bundle
    response = client.post("/predict", json={"symbol": "NOPE", "model": "lstm"})
    assert response.status_code == 404
    body = response.json()
    assert body["error"] == "model_not_found"
    assert body["status_code"] == 404


def test_unknown_model_returns_404(api_bundle):
    client, _, _ = api_bundle
    response = client.post("/predict", json={"symbol": "SPY", "model": "transformer"})
    assert response.status_code == 404


def test_invalid_alpha_returns_422(api_bundle):
    client, _, _ = api_bundle
    response = client.post("/predict", json={"symbol": "SPY", "model": "lstm", "alpha": 1.5})
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_horizon_mismatch_returns_422(api_bundle):
    client, _, _ = api_bundle
    response = client.post("/predict", json={"symbol": "SPY", "model": "lstm", "horizon": 3})
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"


def test_nan_history_returns_clean_422(api_bundle):
    client, _, _ = api_bundle
    payload = {
        "symbol": "SPY",
        "model": "ridge",
        "history": [{"date": "2024-01-01", "close": float("nan")}],
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_short_history_returns_422(api_bundle):
    client, config, _ = api_bundle
    payload = {"symbol": "SPY", "model": "ridge", "history": _history(config, n=40)}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_request_id_header_is_echoed(api_bundle):
    client, _, _ = api_bundle
    response = client.get("/health", headers={"x-request-id": "abc123"})
    assert response.headers["x-request-id"] == "abc123"
    assert "x-process-time-ms" in response.headers


def test_internal_error_returns_500_json(api_bundle, monkeypatch):
    client, _, service = api_bundle

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(service, "predict_payload", boom)
    app = create_app(service)
    with TestClient(app, raise_server_exceptions=False) as broken:
        response = broken.post("/predict", json={"symbol": "SPY", "model": "lstm"})
    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"

"""Forecaster interface tests across all five models."""

from __future__ import annotations

import numpy as np
import pytest

from finforecast.config import MODEL_NAMES
from finforecast.models.arima import ARIMAForecaster
from finforecast.models.lstm import LSTMForecaster
from finforecast.models.naive import DriftForecaster, RandomWalkForecaster
from finforecast.models.registry import build_model


@pytest.fixture(scope="module")
def fitted(model_config, model_slices):
    X, y, series, train, val, test = model_slices
    models = {}
    for name in MODEL_NAMES:
        model = build_model(name, model_config)
        model.fit(
            X.iloc[train],
            y.iloc[train],
            series.iloc[train],
            X.iloc[val],
            y.iloc[val],
        )
        models[name] = model
    point, lower, upper = models["ridge"].predict_interval(X.iloc[test], series, 0.9)
    return {
        "models": models,
        "X": X,
        "y": y,
        "series": series,
        "test": test,
        "point": point,
        "lower": lower,
        "upper": upper,
    }


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forecaster_predicts_finite_shape(fitted, name):
    ctx = fitted
    X = ctx["X"].iloc[ctx["test"]]
    preds = ctx["models"][name].predict(X, ctx["series"])
    assert preds.shape == (len(X),)
    assert np.isfinite(preds).all()


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_interval_brackets_point(fitted, name):
    ctx = fitted
    X = ctx["X"].iloc[ctx["test"]]
    point, lower, upper = ctx["models"][name].predict_interval(X, ctx["series"], 0.9)
    assert len(point) == len(lower) == len(upper) == len(X)
    assert np.all(lower <= point + 1e-12)
    assert np.all(point <= upper + 1e-12)
    assert np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_save_and_load_roundtrip(fitted, tmp_path, name):
    ctx = fitted
    model = ctx["models"][name]
    X = ctx["X"].iloc[ctx["test"]]
    expected = model.predict(X, ctx["series"])
    ext = "pt" if name == "lstm" else "pkl"
    path = tmp_path / f"model.{ext}"
    model.save(path)
    assert path.exists()
    loaded = LSTMForecaster.load(path) if name == "lstm" else type(model).load(path)
    np.testing.assert_allclose(loaded.predict(X, ctx["series"]), expected, rtol=0, atol=1e-8)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_train_dispersion_is_positive(fitted, name):
    assert fitted["models"][name].train_dispersion_ > 0


def test_lstm_is_deterministic_under_fixed_seed(model_config, model_slices):
    X, y, series, train, val, test = model_slices
    preds = []
    for _ in range(2):
        model = LSTMForecaster(model_config, seed=7)
        model.fit(X.iloc[train], y.iloc[train], series.iloc[train], X.iloc[val], y.iloc[val])
        preds.append(model.predict(X.iloc[test], series))
    np.testing.assert_allclose(preds[0], preds[1], rtol=0, atol=1e-8)


def test_lstm_records_loss_history(fitted):
    model = fitted["models"]["lstm"]
    assert len(model.loss_history_) >= 1
    first = model.loss_history_[0]["val_loss"]
    best = min(r["val_loss"] for r in model.loss_history_)
    assert np.isfinite(first) and np.isfinite(best)
    assert best <= first + 1e-6
    assert model.best_val_loss_ is not None


def test_lstm_interval_is_reproducible(fitted):
    ctx = fitted
    model = ctx["models"]["lstm"]
    X = ctx["X"].iloc[ctx["test"]]
    a = model.predict_interval(X, ctx["series"], 0.8)
    b = model.predict_interval(X, ctx["series"], 0.8)
    for left, right in zip(a, b, strict=False):
        np.testing.assert_allclose(left, right, rtol=0, atol=1e-9)


def test_lstm_missing_feature_raises(fitted):
    ctx = fitted
    model = ctx["models"]["lstm"]
    X = ctx["X"].iloc[ctx["test"]].drop(columns=["f_ret_lag_1"])
    with pytest.raises(KeyError):
        model.predict(X, ctx["series"])


def test_arima_selected_small_grid(fitted):
    model = fitted["models"]["arima"]
    assert isinstance(model, ARIMAForecaster)
    p, d, q = model.order_
    assert 0 <= p <= 1 and 0 <= d <= 1 and 0 <= q <= 1
    assert model.selection_table_
    assert np.isfinite(model.aic_)


def test_naive_predicts_zero(fitted):
    ctx = fitted
    model = ctx["models"]["naive"]
    preds = model.predict(ctx["X"].iloc[ctx["test"]], ctx["series"])
    assert np.all(preds == 0.0)
    assert isinstance(model, RandomWalkForecaster)


def test_drift_is_not_constant_zero(fitted):
    ctx = fitted
    model = ctx["models"]["drift"]
    preds = model.predict(ctx["X"].iloc[ctx["test"]], ctx["series"])
    assert isinstance(model, DriftForecaster)
    assert np.std(preds) > 0


def test_ridge_alpha_from_configured_grid(fitted, model_config):
    model = fitted["models"]["ridge"]
    assert model.alpha_ in model_config.ridge_alphas
    assert model.scaler_ is not None


def test_registry_unknown_model_raises(model_config):
    with pytest.raises(KeyError):
        build_model("transformer", model_config)


def test_registry_names_match_config():
    assert set(MODEL_NAMES) == {"naive", "drift", "ridge", "arima", "lstm"}


def test_metadata_has_feature_contract(fitted):
    ctx = fitted
    meta = ctx["models"]["ridge"].metadata()
    assert meta["name"] == "ridge"
    assert meta["n_features"] == len(ctx["X"].columns)
    assert meta["seed"] == 11

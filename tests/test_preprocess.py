"""Preprocessing, stationarity and scaler-fit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finforecast.config import Config
from finforecast.features.build import normalize_apply, normalize_fit
from finforecast.features.preprocess import (
    clean_series,
    stationarity_report,
    to_log_returns,
)


def test_to_log_returns_hand_value():
    s = pd.Series([100.0, 110.0], index=pd.bdate_range("2020-01-01", periods=2))
    out = to_log_returns(s)
    assert out.iloc[1] == pytest.approx(np.log(1.1))
    assert np.isnan(out.iloc[0])


def test_window_selection_and_gap_filling(raw_series):
    clean, report = clean_series(raw_series)
    assert report["n_missing_filled"] > 0
    assert report["n_missing_remaining"] == 0
    assert clean.index.is_monotonic_increasing
    assert clean.index.equals(pd.bdate_range(clean.index.min(), clean.index.max()))
    assert clean["close"].notna().all()
    assert (clean["close"] > 0).all()
    assert report["pct_missing_filled"] > 0


def test_market_holidays_are_not_filled(raw_series):
    holiday = raw_series.index[500]
    clean, _ = clean_series(raw_series.drop(index=holiday))
    assert holiday not in clean.index


def test_leading_nan_rows_are_dropped():
    idx = pd.bdate_range("2020-01-01", periods=100)
    close = np.linspace(100, 120, 100)
    close[:3] = np.nan
    df = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
        index=idx,
    )
    clean, report = clean_series(df)
    assert clean.index[0] == idx[4]  # first row plus the undefined first return
    assert report["rows_after"] <= len(idx)


def test_outlier_winsorisation_counts_and_bounds(raw_series):
    df = raw_series.copy()
    at = 300
    for col in ("open", "high", "low", "close"):
        df.iloc[at, df.columns.get_loc(col)] *= 1.6
    clean, report = clean_series(df)
    assert report["n_outliers_clipped"] >= 1
    date = df.index[at]
    raw_ret = np.log(df["close"]).diff().loc[date]
    clipped_ret = clean["log_return"].loc[date]
    assert abs(clipped_ret) < abs(raw_ret)
    assert report["mad_window"] == 252


def test_stationarity_report_shape(clean_frame):
    report = stationarity_report(clean_frame["close"], name="SPY")
    assert report["series"] == "SPY"
    assert report["prices_nonstationary"] is True
    assert report["returns_stationary"] is True
    assert report["level"]["adf_pvalue"] >= 0.05
    assert report["log_returns"]["adf_pvalue"] < 0.05
    assert 0.0 <= report["level"]["kpss_pvalue"] <= 0.11
    assert "prices" in report["verdict"]


def test_stationarity_rejects_short_series():
    with pytest.raises(ValueError):
        stationarity_report(pd.Series(np.arange(10, dtype=float)))


def test_scaler_fit_on_train_only(feature_bundle):
    X, _ = feature_bundle
    train = X.iloc[:200]
    test = X.iloc[200:210]
    scaler = normalize_fit(train)
    np.testing.assert_allclose(scaler.mean_, train.to_numpy().mean(axis=0), rtol=0, atol=1e-12)
    transformed = normalize_apply(scaler, test)
    expected_first = (test.iloc[0].to_numpy() - scaler.mean_) / scaler.scale_
    np.testing.assert_allclose(transformed.iloc[0].to_numpy(), expected_first, atol=1e-10)
    assert transformed.index.equals(test.index)


def test_non_positive_prices_rejected(raw_series):
    df = raw_series.copy()
    df.iloc[10, df.columns.get_loc("close")] = -1.0
    with pytest.raises(ValueError):
        clean_series(df)


def test_clean_report_is_json_serialisable(raw_series):
    _, report = clean_series(raw_series)
    import json

    json.dumps(report)
    assert isinstance(report["n_outliers_clipped"], int)


def test_config_creates_directories(tmp_path):
    config = Config(root=tmp_path)
    assert config.raw_dir.exists()
    assert config.processed_dir.exists()
    assert config.figures_dir.exists()
    assert config.raw_path("spy").name == "SPY.csv"

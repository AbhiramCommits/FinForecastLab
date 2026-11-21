"""Leakage tests: the runtime guard must pass clean features and catch leaks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finforecast.config import Config
from finforecast.features.build import assert_no_lookahead, make_features


@pytest.fixture(scope="module")
def config(tmp_path_factory) -> Config:
    return Config(root=tmp_path_factory.mktemp("leakage"), horizon=1)


def test_no_lookahead_passes_on_point_in_time_features(clean_frame, config):
    assert assert_no_lookahead(clean_frame, config, n_checks=3) is True


def _leaky_centered(df: pd.DataFrame, cfg: Config):
    ret = df["log_return"]
    X = pd.DataFrame({"leak": ret.rolling(21, center=True).mean()}).dropna()
    y = np.log(df["close"].shift(-cfg.horizon) / df["close"]).loc[X.index]
    return X, y


def _leaky_future_lag(df: pd.DataFrame, cfg: Config):
    ret = df["log_return"]
    X = pd.DataFrame({"leak": ret.shift(-5)}).dropna()
    y = np.log(df["close"].shift(-cfg.horizon) / df["close"]).loc[X.index]
    return X, y


@pytest.mark.parametrize("builder", [_leaky_centered, _leaky_future_lag])
def test_leaky_feature_is_caught(clean_frame, config, builder):
    with pytest.raises(AssertionError, match="look-ahead"):
        assert_no_lookahead(clean_frame, config, feature_builder=builder)


def test_feature_builder_is_causal_by_construction(clean_frame, config):
    X, y = make_features(clean_frame, config)
    assert "target" not in X.columns
    assert all(not c.endswith("_future") for c in X.columns)
    assert len(X) == len(clean_frame) - 63
    assert len(y) == len(X)


def test_truncated_features_match_row(clean_frame, config):
    X_full, _ = make_features(clean_frame, config)
    cut = 800
    X_trunc, _ = make_features(clean_frame.iloc[: cut + 1], config)
    date = clean_frame.index[cut]
    np.testing.assert_allclose(
        X_full.loc[date].to_numpy(dtype=float),
        X_trunc.loc[date].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    )


def test_short_series_rejected(clean_frame, config):
    with pytest.raises(AssertionError):
        assert_no_lookahead(clean_frame.iloc[:50], config)

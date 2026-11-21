"""Data loader tests: synthetic determinism, offline cache, provenance."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from finforecast.config import Config
from finforecast.data.loader import (
    _standardize,
    fetch_series,
    generate_synthetic_series,
    load_dataset,
)


def test_synthetic_series_is_deterministic():
    a = generate_synthetic_series("SPY", "2018-01-01", "2020-12-31", seed=42)
    b = generate_synthetic_series("SPY", "2018-01-01", "2020-12-31", seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_different_symbols_differ():
    a = generate_synthetic_series("SPY", "2018-01-01", "2020-12-31", seed=42)
    b = generate_synthetic_series("AAPL", "2018-01-01", "2020-12-31", seed=42)
    assert not np.allclose(a["close"], b["close"])


def test_synthetic_shape_and_pathology():
    df = generate_synthetic_series("TLT", "2018-01-01", "2020-12-31", seed=1)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert (df["close"].dropna() > 0).all()
    assert (df["high"].dropna() >= df["low"].dropna()).all()
    assert df.isna().any().any()  # injected gaps
    log_ret = np.log(df["close"]).diff()
    assert log_ret.abs().max() > 0.05  # jumps / outliers present


def test_synthetic_short_range_raises():
    with pytest.raises(ValueError):
        generate_synthetic_series("SPY", "2020-01-01", "2020-01-10", seed=1)


def test_standardize_handles_capitalised_columns():
    raw = pd.DataFrame(
        {
            "Date": pd.bdate_range("2020-01-01", periods=3),
            "Open": [1.0, 2.0, 3.0],
            "High": [2.0, 3.0, 4.0],
            "Low": [0.5, 1.5, 2.5],
            "Close": [1.5, 2.5, 3.5],
            "Volume": [100, 200, 300],
        }
    )
    out = _standardize(raw)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index[0] == pd.Timestamp("2020-01-01")


def test_cache_is_preferred_offline(tmp_path):
    config = Config(root=tmp_path)
    dates = pd.bdate_range("2019-01-01", periods=60)
    close = np.linspace(100, 120, 60)
    frame = pd.DataFrame(
        {"date": dates, "open": close, "high": close, "low": close, "close": close, "volume": 1}
    )
    config.raw_path("SPY").write_text(frame.to_csv(index=False))
    out = fetch_series("SPY", "2019-01-01", "2020-12-31", config.raw_dir)
    assert out.attrs["source"] == "cache"
    assert len(out) == 60


def test_offline_without_cache_raises(tmp_path):
    config = Config(root=tmp_path)
    with pytest.raises(RuntimeError, match="offline"):
        fetch_series("SPY", "2019-01-01", "2020-12-31", config.raw_dir)


def test_load_dataset_writes_provenance(tmp_path):
    config = Config(root=tmp_path, tickers=("SPY", "AAPL"), seed=9)
    dataset = load_dataset(config)
    assert set(dataset) == {"SPY", "AAPL"}
    provenance = json.loads(config.provenance_path.read_text())
    assert provenance["SPY"]["source"] == "synthetic"
    assert provenance["SPY"]["rows"] == len(dataset["SPY"])
    assert provenance["SPY"]["synthetic_seed"] == 9
    assert config.raw_path("SPY").exists()
    assert config.raw_path("AAPL").exists()


def test_second_load_keeps_original_source(tmp_path):
    config = Config(root=tmp_path, tickers=("SPY",), seed=9)
    load_dataset(config)
    load_dataset(config)
    provenance = json.loads(config.provenance_path.read_text())
    assert provenance["SPY"]["source"] == "synthetic"
    assert provenance["SPY"]["cached_from_disk"] is True

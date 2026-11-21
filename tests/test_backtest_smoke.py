"""End-to-end backtest smoke test on synthetic data."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from finforecast.backtest.engine import save_result
from finforecast.config import Config
from finforecast.data.loader import generate_synthetic_series
from finforecast.features.build import make_features
from finforecast.features.preprocess import clean_series


@pytest.fixture(scope="module")
def smoke_project(tmp_path_factory):
    root = tmp_path_factory.mktemp("smoke")
    config = Config(root=root, tickers=("SPY",), seed=5)
    raw = generate_synthetic_series("SPY", "2011-01-01", "2020-12-31", seed=5)
    clean, _ = clean_series(raw)
    X, y = make_features(clean, config)
    data = X.copy()
    data["target"] = y
    data["close"] = clean["close"].reindex(X.index)
    data["log_return"] = clean["log_return"].reindex(X.index)
    data.index.name = "date"
    data.to_parquet(config.processed_path("SPY"))
    return config, root


def test_run_experiments_fast_end_to_end(smoke_project):
    config, root = smoke_project
    from scripts import run_experiments

    out = root / "out"
    run_experiments.main(
        [
            "--fast",
            "--symbols",
            "SPY",
            "--models",
            "naive,ridge",
            "--root",
            str(root),
            "--output-dir",
            str(out),
        ]
    )

    required = [
        out / "backtest_metrics.csv",
        out / "summary.json",
        out / "equity_curves.csv",
        out / "FINDINGS.md",
        out / "figures" / "SPY_equity.png",
        out / "figures" / "SPY_scatter.png",
        out / "figures" / "SPY_drawdown.png",
        out / "figures" / "SPY_coverage.png",
        out / "predictions" / "SPY_naive.csv",
        out / "predictions" / "SPY_ridge.csv",
    ]
    for path in required:
        assert path.exists(), f"missing artifact {path}"

    metrics = pd.read_csv(out / "backtest_metrics.csv")
    assert len(metrics) == 2
    assert set(metrics["model"]) == {"naive", "ridge"}
    assert (metrics["fold_count"] >= 1).all()
    assert (metrics["oos_days"] >= 100).all()
    assert metrics["coverage_80"].between(0, 1).all()
    assert metrics["coverage_95"].between(0, 1).all()

    summary = json.loads((out / "summary.json").read_text())
    assert summary["folds"] >= 1
    assert summary["oos_days"] >= 100
    assert summary["embargo"] == 1
    assert "sharpe" in summary["best_by_metric"]


def test_missing_processed_data_raises(tmp_path):
    from finforecast.backtest.engine import run_backtest

    config = Config(root=tmp_path, tickers=("MISSING",))
    with pytest.raises(FileNotFoundError):
        run_backtest("naive", "MISSING", config)


def test_save_result_writes_predictions(smoke_project, tmp_path):
    from finforecast.backtest.engine import run_backtest

    config, _ = smoke_project
    result = run_backtest("naive", "SPY", config, progress=False)
    out_config = Config(root=tmp_path, tickers=("SPY",))
    path = save_result(result, out_config)
    assert path.exists()
    frame = pd.read_csv(path)
    assert {"pred", "y_true", "lower80", "upper80", "position", "fold"} <= set(frame.columns)
    assert len(frame) == result.oos_days
    assert np.isfinite(frame["pred"]).all()

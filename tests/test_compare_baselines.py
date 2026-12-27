"""The baseline comparison must see an edge that exists and none that does not."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_baselines import compare  # noqa: E402


def _frame(signal: float) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    truth = rng.normal(0.0003, 0.01, 2000)
    noise = rng.normal(0, 0.002, 2000)
    pred = signal * truth + noise
    return pd.DataFrame(
        {
            "y_true": truth,
            "pred": pred,
            "strategy_return": np.sign(pred) * np.expm1(truth),
            "benchmark_return": np.expm1(truth),
        }
    )


def test_noise_is_not_an_edge():
    row = compare(_frame(0.0))
    assert row["rmse_vs_zero_forecast"] > 1
    assert row["direction_p_value"] > 0.01
    assert row["sharpe_gap_low"] < 0 < row["sharpe_gap_high"] or row["sharpe_gap_high"] < 0


def test_real_signal_is_found():
    row = compare(_frame(0.5))
    assert row["rmse_vs_zero_forecast"] < 1
    assert row["dm_p_value"] < 0.001
    assert row["direction_right"] > row["always_up_right"]
    assert row["sharpe_gap_low"] > 0

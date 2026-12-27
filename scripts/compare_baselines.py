#!/usr/bin/env python
"""Compare every model with the baselines that cost nothing.

- Error: squared error against a zero-return forecast, with a Diebold-Mariano test.
- Direction: share of days called correctly, against always saying "up".
- Money: Sharpe ratio after costs, against holding the asset, with a bootstrap interval
  for the difference (blocks of 21 days).

Usage::

    python scripts/compare_baselines.py [--results results]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

DAYS = 252


def diebold_mariano(loss_model: np.ndarray, loss_base: np.ndarray, lags: int = 5) -> float:
    """Two-sided p-value for equal mean loss, with a Newey-West variance."""
    gap = loss_model - loss_base
    centred = gap - gap.mean()
    n = len(gap)
    variance = centred @ centred / n
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (centred[lag:] @ centred[:-lag]) / n
    if variance <= 0:
        return float("nan")
    return float(2 * norm.sf(abs(gap.mean()) / np.sqrt(variance / n)))


def sharpe(returns: np.ndarray) -> np.ndarray:
    spread = returns.std(axis=-1, ddof=1)
    return np.sqrt(DAYS) * returns.mean(axis=-1) / np.where(spread > 0, spread, np.nan)


def sharpe_gap_interval(
    model: np.ndarray, hold: np.ndarray, draws: int = 2000, block: int = 21, seed: int = 7
) -> tuple[float, float]:
    """95% interval for Sharpe(model) - Sharpe(hold), resampling the same days for both."""
    rng = np.random.default_rng(seed)
    n = len(model)
    starts = rng.integers(0, n, size=(draws, n // block + 1))
    days = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    gap = sharpe(model[days]) - sharpe(hold[days])
    low, high = np.nanpercentile(gap, [2.5, 97.5])
    return float(low), float(high)


def compare(frame: pd.DataFrame) -> dict:
    frame = frame.dropna(subset=["y_true"])
    truth, pred = frame["y_true"].to_numpy(), frame["pred"].to_numpy()
    moved = truth != 0
    right = int((np.sign(pred[moved]) == np.sign(truth[moved])).sum())
    up_share = float((truth[moved] > 0).mean())
    row = {
        "oos_days": len(frame),
        "rmse": np.sqrt(np.mean((truth - pred) ** 2)),
        "rmse_vs_zero_forecast": np.sqrt(np.mean((truth - pred) ** 2) / np.mean(truth**2)),
        "dm_p_value": diebold_mariano((truth - pred) ** 2, truth**2),
        "direction_right": right / moved.sum(),
        "always_up_right": up_share,
        "direction_p_value": binomtest(right, int(moved.sum()), up_share).pvalue,
    }
    strategy = frame["strategy_return"].to_numpy()
    hold = frame["benchmark_return"].to_numpy()
    row["sharpe"], row["sharpe_hold"] = float(sharpe(strategy)), float(sharpe(hold))
    row["sharpe_gap_low"], row["sharpe_gap_high"] = sharpe_gap_interval(strategy, hold)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows = []
    for path in sorted((args.results / "predictions").glob("*.csv")):
        symbol, model = path.stem.split("_", 1)
        if model != "naive":  # the zero forecast is the baseline itself
            rows.append({"symbol": symbol, "model": model} | compare(pd.read_csv(path)))
    table = pd.DataFrame(rows).round(4)
    table.to_csv(args.results / "baseline_comparison.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

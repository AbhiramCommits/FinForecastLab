"""Statistical and financial metrics.

Conventions
-----------
* Returns are daily *simple* decimals (0.01 = 1%).
* ``max_drawdown`` is negative (peak-to-trough), e.g. ``-0.25`` for -25%.
* Ratios are annualised with 252 trading days.
* MAPE/SMAPE are reported in percent and ignore near-zero actuals (MAPE) or
  use a symmetric denominator (SMAPE), so a zero return never divides by zero.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from finforecast.models.calibration import coverage as _coverage

TRADING_DAYS = 252
_EPS = 1e-12


def _arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(y) != len(p):
        raise ValueError("y_true and y_pred must have equal length")
    mask = np.isfinite(y) & np.isfinite(p)
    return y[mask], p[mask]


def rmse(y_true, y_pred) -> float:
    y, p = _arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else float("nan")


def mae(y_true, y_pred) -> float:
    y, p = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(y - p))) if len(y) else float("nan")


def mape(y_true, y_pred, eps: float = 1e-8) -> float:
    """Mean absolute percentage error in percent; zeros are excluded."""
    y, p = _arrays(y_true, y_pred)
    mask = np.abs(y) > eps
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100.0)


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE in percent."""
    y, p = _arrays(y_true, y_pred)
    if len(y) == 0:
        return float("nan")
    denom = np.abs(y) + np.abs(p) + _EPS
    return float(np.mean(2.0 * np.abs(y - p) / denom) * 100.0)


def directional_accuracy(y_true, y_pred) -> float:
    """Fraction of forecasts whose sign matches the realised return's sign."""
    y, p = _arrays(y_true, y_pred)
    if len(y) == 0:
        return float("nan")
    return float(np.mean(np.sign(y) == np.sign(p)))


def information_coefficient(y_true, y_pred) -> float:
    """Spearman rank correlation between forecasts and realised returns."""
    import warnings

    y, p = _arrays(y_true, y_pred)
    if len(y) < 3 or np.std(y) == 0 or np.std(p) == 0:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat = spearmanr(p, y).statistic
    return float(stat) if np.isfinite(stat) else float("nan")


def annualized_return(returns, periods: int = TRADING_DAYS) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return float("nan")
    growth = float(np.prod(1.0 + r))
    if growth <= 0:
        return -1.0
    return float(growth ** (periods / len(r)) - 1.0)


def annualized_vol(returns, periods: int = TRADING_DAYS) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return float("nan")
    return float(np.std(r, ddof=1) * np.sqrt(periods))


def sharpe_ratio(returns, risk_free: float = 0.0, periods: int = TRADING_DAYS) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)] - risk_free / periods
    if len(r) < 2:
        return float("nan")
    sd = float(np.std(r, ddof=1))
    if sd == 0:
        return float("nan")
    return float(np.mean(r) / sd * np.sqrt(periods))


def sortino_ratio(returns, risk_free: float = 0.0, periods: int = TRADING_DAYS) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)] - risk_free / periods
    if len(r) < 2:
        return float("nan")
    downside = np.minimum(r, 0.0)
    dd = float(np.sqrt(np.mean(downside**2)))
    if dd == 0:
        return float("nan")
    return float(np.mean(r) / dd * np.sqrt(periods))


def equity_curve(returns, initial: float = 1.0) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    return initial * np.cumprod(1.0 + r)


def drawdown_series(returns) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return np.array([], dtype=float)
    eq = equity_curve(r)
    peak = np.maximum.accumulate(eq)
    return eq / peak - 1.0


def max_drawdown(returns) -> float:
    """Most negative peak-to-trough return (``-0.25`` means -25%)."""
    dd = drawdown_series(returns)
    return float(np.min(dd)) if len(dd) else float("nan")


def calmar_ratio(returns, periods: int = TRADING_DAYS) -> float:
    mdd = max_drawdown(returns)
    if mdd == 0 or not np.isfinite(mdd):
        return float("nan")
    return float(annualized_return(returns, periods) / abs(mdd))


def information_ratio(returns, benchmark_returns, periods: int = TRADING_DAYS) -> float:
    r = np.asarray(returns, dtype=float)
    b = np.asarray(benchmark_returns, dtype=float)
    n = min(len(r), len(b))
    r, b = r[:n], b[:n]
    mask = np.isfinite(r) & np.isfinite(b)
    active = r[mask] - b[mask]
    if len(active) < 2:
        return float("nan")
    sd = float(np.std(active, ddof=1))
    if sd == 0:
        return float("nan")
    return float(np.mean(active) / sd * np.sqrt(periods))


def hit_rate(returns) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    return float(np.mean(r > 0)) if len(r) else float("nan")


def turnover(positions) -> float:
    """Average absolute change in position per trading day."""
    p = np.asarray(positions, dtype=float)
    p = p[np.isfinite(p)]
    if len(p) == 0:
        return 0.0
    changes = np.abs(np.diff(np.concatenate([[0.0], p])))
    return float(np.mean(changes))


def interval_coverage(y_true, lower, upper) -> float:
    return _coverage(y_true, lower, upper)


def net_strategy_returns(
    positions,
    simple_returns,
    cost_bps: float = 5.0,
) -> np.ndarray:
    """Position P&L minus transaction costs on position changes.

    ``positions[t]`` is set at the close of ``t`` and earns the return from
    ``t`` to ``t+1`` (``simple_returns[t]``).  Costs are charged when the
    position changes, including from flat at the start.
    """
    pos = np.asarray(positions, dtype=float)
    r = np.asarray(simple_returns, dtype=float)
    if len(pos) != len(r):
        raise ValueError("positions and returns must have equal length")
    prev = np.concatenate([[0.0], pos[:-1]])
    costs = np.abs(pos - prev) * (cost_bps / 10_000.0)
    return pos * r - costs


def compute_all_metrics(
    y_true,
    y_pred,
    lower80,
    upper80,
    lower95,
    upper95,
    strategy_returns,
    benchmark_returns,
    positions,
) -> dict:
    """One flat metrics dictionary for a backtest."""
    y_true = np.asarray(y_true, dtype=float)
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "directional_accuracy": directional_accuracy(y_true, y_pred),
        "information_coefficient": information_coefficient(y_true, y_pred),
        "annualized_return": annualized_return(strategy_returns),
        "annualized_vol": annualized_vol(strategy_returns),
        "sharpe": sharpe_ratio(strategy_returns),
        "sortino": sortino_ratio(strategy_returns),
        "max_drawdown": max_drawdown(strategy_returns),
        "calmar": calmar_ratio(strategy_returns),
        "information_ratio": information_ratio(strategy_returns, benchmark_returns),
        "hit_rate": hit_rate(strategy_returns),
        "turnover": turnover(positions),
        "coverage_80": interval_coverage(y_true, lower80, upper80),
        "coverage_95": interval_coverage(y_true, lower95, upper95),
        "mean_interval_width_80": float(np.nanmean(np.asarray(upper80) - np.asarray(lower80))),
        "mean_interval_width_95": float(np.nanmean(np.asarray(upper95) - np.asarray(lower95))),
        "benchmark_annualized_return": annualized_return(benchmark_returns),
        "benchmark_sharpe": sharpe_ratio(benchmark_returns),
        "benchmark_max_drawdown": max_drawdown(benchmark_returns),
    }

"""Interval calibration utilities.

Intervals are only useful if their coverage is measured.  These helpers turn
a residual distribution into an interval and score the realised coverage of
any interval, so the README can report what actually happened instead of what
was assumed.
"""

from __future__ import annotations

import numpy as np


def _clean(residuals: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(residuals, dtype=float).reshape(-1)
    return arr[np.isfinite(arr)]


def empirical_interval(
    residuals: np.ndarray | list[float],
    alpha: float = 0.9,
) -> tuple[float, float]:
    """Return the central ``alpha`` empirical quantile interval of residuals.

    The interval is expressed in *residual* units: add it to a point forecast.
    Falls back to a Gaussian band when fewer than 10 residuals are available.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    arr = _clean(residuals)
    if len(arr) < 10:
        sigma = float(np.std(arr)) if len(arr) else 0.0
        from scipy.stats import norm

        z = float(norm.ppf(1.0 - (1.0 - alpha) / 2.0))
        return -z * sigma, z * sigma
    lower_q = (1.0 - alpha) / 2.0
    upper_q = 1.0 - lower_q
    return float(np.quantile(arr, lower_q)), float(np.quantile(arr, upper_q))


def coverage(
    y_true: np.ndarray | list[float],
    lower: np.ndarray | list[float],
    upper: np.ndarray | list[float],
) -> float:
    """Fraction of observations inside ``[lower, upper]`` (NaN rows ignored)."""
    y = np.asarray(y_true, dtype=float).reshape(-1)
    lo = np.asarray(lower, dtype=float).reshape(-1)
    hi = np.asarray(upper, dtype=float).reshape(-1)
    if not (len(y) == len(lo) == len(hi)):
        raise ValueError("y_true, lower and upper must have equal length")
    mask = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if mask.sum() == 0:
        return float("nan")
    inside = (y[mask] >= lo[mask]) & (y[mask] <= hi[mask])
    return float(inside.mean())


def mean_interval_width(
    lower: np.ndarray | list[float],
    upper: np.ndarray | list[float],
) -> float:
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    mask = np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean(hi[mask] - lo[mask])) if mask.any() else float("nan")

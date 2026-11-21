"""Interval calibration and coverage tests."""

from __future__ import annotations

import numpy as np
import pytest

from finforecast.models.calibration import (
    coverage,
    empirical_interval,
    mean_interval_width,
)


def test_empirical_interval_is_central_and_wider_for_95():
    rng = np.random.default_rng(0)
    residuals = rng.normal(0, 0.01, size=5000)
    lo80, hi80 = empirical_interval(residuals, 0.8)
    lo95, hi95 = empirical_interval(residuals, 0.95)
    assert lo80 < 0 < hi80
    assert lo95 < lo80 and hi95 > hi80
    assert lo80 == pytest.approx(-1.2816 * 0.01, abs=0.0005)
    assert hi95 == pytest.approx(1.96 * 0.01, abs=0.0008)


def test_gaussian_90_interval_coverage_in_sane_band():
    rng = np.random.default_rng(1)
    residuals = rng.normal(0, 1, size=20000)
    lo, hi = empirical_interval(residuals, 0.9)
    y = rng.normal(0, 1, size=20000)
    assert 0.86 <= coverage(y, np.full_like(y, lo), np.full_like(y, hi)) <= 0.94


def test_coverage_hand_value():
    assert coverage([0, 1, 2], [-1, 0, 3], [1, 2, 3]) == pytest.approx(2 / 3)


def test_coverage_ignores_nan_rows():
    y = [0.0, np.nan, 2.0]
    lo = [-1.0, -1.0, -1.0]
    hi = [1.0, 1.0, 1.0]
    assert coverage(y, lo, hi) == pytest.approx(0.5)


def test_coverage_length_mismatch_raises():
    with pytest.raises(ValueError):
        coverage([1, 2], [0], [2, 3])


def test_invalid_alpha_raises():
    with pytest.raises(ValueError):
        empirical_interval([0.1, 0.2, 0.3], 0.0)
    with pytest.raises(ValueError):
        empirical_interval([0.1, 0.2, 0.3], 1.0)


def test_small_residual_fallback_is_gaussian():
    lo, hi = empirical_interval([0.01, -0.01], 0.9)
    assert lo < 0 < hi
    assert lo == pytest.approx(-hi)


def test_mean_interval_width():
    assert mean_interval_width([-1, 0], [1, 2]) == pytest.approx(2.0)
    assert np.isnan(mean_interval_width([np.nan], [np.nan]))

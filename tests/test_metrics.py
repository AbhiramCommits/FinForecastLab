"""Metric tests against hand-computed fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from finforecast.backtest import metrics as m


def test_rmse_mae_hand_values():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.0, 3.0, 1.0])
    # errors 0, -1, 2 -> mae = 1, rmse = sqrt(5/3)
    assert m.mae(y, p) == pytest.approx(1.0)
    assert m.rmse(y, p) == pytest.approx(np.sqrt(5.0 / 3.0))


def test_mape_ignores_zero_actuals():
    y = np.array([0.0, 0.1, -0.2])
    p = np.array([0.05, 0.09, -0.1])
    # only |0.1| and |0.2| count: (10% + 50%) / 2
    assert m.mape(y, p) == pytest.approx(30.0)


def test_mape_all_zero_returns_nan():
    assert np.isnan(m.mape([0.0, 0.0], [0.01, 0.02]))


def test_smape_hand_value():
    assert m.smape([0.1], [0.2]) == pytest.approx(2 * 0.1 / 0.3 * 100)


def test_directional_accuracy_hand_value():
    y = [0.01, -0.02, 0.0]
    p = [0.005, 0.001, 0.0]
    assert m.directional_accuracy(y, p) == pytest.approx(2.0 / 3.0)


def test_information_coefficient_perfect_rank():
    assert m.information_coefficient([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)


def test_information_coefficient_constant_forecast_is_nan():
    assert np.isnan(m.information_coefficient([1, 2, 3], [0, 0, 0]))


def test_annualized_return_constant_growth():
    r = np.full(252, 0.001)
    assert m.annualized_return(r) == pytest.approx(1.001**252 - 1, rel=1e-3)


def test_annualized_vol_constant_is_zero():
    assert m.annualized_vol(np.full(100, 0.001)) == pytest.approx(0.0)


def test_sharpe_ratio_known_two_point_case():
    # mean 0.01, sample std 0.0141421 -> 0.7071 * sqrt(252)
    assert m.sharpe_ratio([0.02, 0.0]) == pytest.approx(11.22497, rel=1e-4)
    assert m.sharpe_ratio([0.01, 0.01, 0.01]) != m.sharpe_ratio([0.01, 0.01, 0.01])  # nan


def test_sortino_ratio_known_two_point_case():
    assert m.sortino_ratio([0.02, -0.01]) == pytest.approx(11.22497, rel=1e-4)


def test_max_drawdown_known_case():
    # equity 1.1 -> 0.88 -> 0.924, trough is 0.88/1.1 - 1 = -0.2
    assert m.max_drawdown([0.1, -0.2, 0.05]) == pytest.approx(-0.2)


def test_calmar_ratio_uses_max_drawdown():
    r = [0.1, -0.2, 0.05]
    assert m.calmar_ratio(r) == pytest.approx(m.annualized_return(r) / 0.2)


def test_information_ratio_hand_value():
    strat = np.array([0.01, 0.02, -0.005, 0.015])
    bench = np.array([0.005, 0.01, -0.002, 0.01])
    active = strat - bench
    expected = active.mean() / active.std(ddof=1) * np.sqrt(252)
    assert m.information_ratio(strat, bench) == pytest.approx(expected)


def test_hit_rate_hand_value():
    assert m.hit_rate([0.01, -0.02, 0.0, 0.03]) == pytest.approx(0.5)


def test_turnover_hand_value():
    # changes |1-0| + |1-1| + |-1-1| = 3 over 3 days
    assert m.turnover([1.0, 1.0, -1.0]) == pytest.approx(1.0)


def test_interval_coverage_hand_value():
    assert m.interval_coverage([0, 1, 2], [-1, 0, 3], [1, 2, 3]) == pytest.approx(2.0 / 3.0)


def test_net_strategy_returns_charges_position_changes():
    # first day pays 10bp entry cost, second day is cost-free
    net = m.net_strategy_returns([1.0, 1.0], [0.01, 0.01], cost_bps=10)
    assert net[0] == pytest.approx(0.01 - 0.001)
    assert net[1] == pytest.approx(0.01)


def test_net_strategy_returns_length_mismatch_raises():
    with pytest.raises(ValueError):
        m.net_strategy_returns([1.0], [0.01, 0.02])


def test_compute_all_metrics_shape():
    n = 60
    y = np.linspace(-0.01, 0.01, n)
    p = y * 0.5
    out = m.compute_all_metrics(
        y, p, p - 0.01, p + 0.01, p - 0.02, p + 0.02, p * 0.1, y, np.sign(p)
    )
    for key in ("rmse", "sharpe", "max_drawdown", "coverage_80", "coverage_95", "turnover"):
        assert key in out
        assert np.isfinite(out[key]) or np.isnan(out[key])

"""Backtesting package."""

from finforecast.backtest.splitter import n_folds, walk_forward_splits

__all__ = ["walk_forward_splits", "n_folds"]

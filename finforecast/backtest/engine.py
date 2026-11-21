"""Walk-forward backtest engine.

For every fold the engine fits a fresh scaler and model on the training rows
only, predicts the out-of-sample block, records intervals at 80% and 95%,
and concatenates the blocks into one continuous out-of-sample series.  The
trading rule is then applied once on that concatenated series so fold
boundaries do not create artificial fills.

Strategy
--------
``position = side * min(1, |forecast| / (2 * train_dispersion))`` where
``side`` is +1/-1/0 depending on the forecast sign and the configured
threshold.  Scaling by training-only forecast dispersion keeps the sizing
comparable across models without peeking at test predictions.  Costs of
``transaction_cost_bps`` are charged on every change in position.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from finforecast.backtest.metrics import compute_all_metrics, net_strategy_returns
from finforecast.backtest.splitter import walk_forward_splits
from finforecast.config import Config
from finforecast.models.registry import build_model
from finforecast.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    symbol: str
    model: str
    frame: pd.DataFrame
    metrics: dict
    fold_count: int
    oos_days: int
    wall_clock_s: float
    fold_orders: list = field(default_factory=list)

    def metrics_row(self) -> dict:
        row = {
            "model": self.model,
            "symbol": self.symbol,
            "fold_count": self.fold_count,
            "oos_days": self.oos_days,
            "wall_clock_s": round(self.wall_clock_s, 2),
        }
        row.update({k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.metrics.items()})
        return row


def positions_from_forecast(
    forecasts,
    threshold: float = 0.0,
    scale: float | np.ndarray = 0.0,
) -> np.ndarray:
    f = np.asarray(forecasts, dtype=float)
    side = np.where(f > threshold, 1.0, np.where(f < -threshold, -1.0, 0.0))
    sc = np.asarray(scale, dtype=float)
    sc = np.where(np.isfinite(sc) & (sc > 0), sc, 1.0)
    size = np.minimum(1.0, np.abs(f) / sc)
    return side * size


def load_processed(symbol: str, config: Config) -> pd.DataFrame:
    path = config.processed_path(symbol)
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; run `python scripts/make_dataset.py` first"
        )
    return pd.read_parquet(path)


def run_backtest(
    model_name: str,
    symbol: str,
    config: Config,
    data: pd.DataFrame | None = None,
    progress: bool = True,
) -> BacktestResult:
    """Run the embargoed walk-forward backtest for one model and symbol."""
    data = load_processed(symbol, config) if data is None else data
    feature_cols = [c for c in data.columns if c.startswith("f_")]
    if not feature_cols:
        raise ValueError("processed data has no f_* feature columns")
    X = data[feature_cols]
    y = data["target"]
    returns = data["log_return"]
    embargo = max(int(config.embargo), int(config.horizon))

    splits = list(
        walk_forward_splits(
            X.index,
            initial_train=config.initial_train,
            test_size=config.test_size,
            step=config.step,
            embargo=embargo,
            val_size=config.val_size,
            rolling_window=config.rolling_window,
        )
    )
    if not splits:
        raise ValueError("walk-forward configuration produced zero folds")

    start = time.perf_counter()
    blocks: list[pd.DataFrame] = []
    fold_orders: list = []
    for fold_id, (train_idx, val_idx, test_idx) in enumerate(splits):
        model = build_model(model_name, config)
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        if len(val_idx):
            model.fit(
                X_tr,
                y_tr,
                returns.iloc[train_idx],
                X.iloc[val_idx],
                y.iloc[val_idx],
            )
        else:  # pragma: no cover - configs always reserve validation
            model.fit(X_tr, y_tr, returns.iloc[train_idx])
        if hasattr(model, "order_"):
            fold_orders.append(list(model.order_))

        # Give sequence models the rows immediately before the test block so
        # the LSTM window does not jump over the validation/embargo segment.
        context_start = max(0, int(test_idx[0]) - int(config.lookback))
        model.set_context(X.iloc[context_start : int(test_idx[0])])

        intervals = model.predict_intervals(
            X.iloc[test_idx], returns, alphas=(0.8, 0.95)
        )
        point, lo80, hi80 = intervals[0.8]
        _, lo95, hi95 = intervals[0.95]
        dispersion = float(getattr(model, "train_dispersion_", 0.0) or 0.0)
        block = pd.DataFrame(
            {
                "fold": fold_id,
                "y_true": y.iloc[test_idx].to_numpy(),
                "pred": point,
                "lower80": lo80,
                "upper80": hi80,
                "lower95": lo95,
                "upper95": hi95,
                "position_scale": 2.0 * max(dispersion, 1e-6),
            },
            index=X.index[test_idx],
        )
        blocks.append(block)
        if progress and (fold_id % 5 == 0 or fold_id == len(splits) - 1):
            logger.info(
                "%s/%s fold %d/%d: %d test days",
                symbol,
                model_name,
                fold_id + 1,
                len(splits),
                len(test_idx),
            )

    frame = pd.concat(blocks).sort_index()
    frame.index.name = "date"
    positions = positions_from_forecast(
        frame["pred"].to_numpy(),
        threshold=config.signal_threshold,
        scale=frame["position_scale"].to_numpy(),
    )
    simple_returns = np.expm1(frame["y_true"].to_numpy())
    strategy = net_strategy_returns(positions, simple_returns, config.transaction_cost_bps)
    frame["position"] = positions
    frame["strategy_return"] = strategy
    frame["benchmark_return"] = simple_returns
    frame["equity"] = np.cumprod(1.0 + strategy)
    frame["benchmark_equity"] = np.cumprod(1.0 + simple_returns)
    running_peak = np.maximum.accumulate(frame["equity"].to_numpy())
    frame["drawdown"] = frame["equity"].to_numpy() / running_peak - 1.0
    benchmark_peak = np.maximum.accumulate(frame["benchmark_equity"].to_numpy())
    frame["benchmark_drawdown"] = frame["benchmark_equity"].to_numpy() / benchmark_peak - 1.0

    metrics = compute_all_metrics(
        frame["y_true"].to_numpy(),
        frame["pred"].to_numpy(),
        frame["lower80"].to_numpy(),
        frame["upper80"].to_numpy(),
        frame["lower95"].to_numpy(),
        frame["upper95"].to_numpy(),
        strategy,
        simple_returns,
        positions,
    )
    metrics["folds"] = len(splits)
    metrics["embargo"] = embargo
    metrics["oos_days"] = int(len(frame))
    metrics["transaction_cost_bps"] = float(config.transaction_cost_bps)
    metrics["signal_threshold"] = float(config.signal_threshold)
    wall_clock = time.perf_counter() - start

    return BacktestResult(
        symbol=symbol.upper(),
        model=model_name,
        frame=frame,
        metrics=metrics,
        fold_count=len(splits),
        oos_days=int(len(frame)),
        wall_clock_s=float(wall_clock),
        fold_orders=fold_orders,
    )


def save_result(result: BacktestResult, config: Config) -> Path:
    path = config.results_dir / "predictions" / f"{result.symbol}_{result.model}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    result.frame.to_csv(path)
    return path

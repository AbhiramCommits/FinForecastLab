#!/usr/bin/env python
"""Sanity-train one forecaster on one symbol and persist the artifact.

Usage::

    python scripts/train_single.py --model lstm --symbol SPY
    python scripts/train_single.py --model arima --symbol TLT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finforecast.config import Config  # noqa: E402
from finforecast.models.calibration import coverage  # noqa: E402
from finforecast.models.registry import MODEL_NAMES, build_model  # noqa: E402
from finforecast.utils.logging import get_logger  # noqa: E402
from finforecast.utils.seed import set_all_seeds  # noqa: E402

logger = get_logger("finforecast.train_single")


def rmse(y_true, y_pred) -> float:
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = np.isfinite(y) & np.isfinite(p)
    return float(np.sqrt(np.mean((y[mask] - p[mask]) ** 2)))


def mae(y_true, y_pred) -> float:
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = np.isfinite(y) & np.isfinite(p)
    return float(np.mean(np.abs(y[mask] - p[mask])))


def directional_accuracy(y_true, y_pred) -> float:
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = np.isfinite(y) & np.isfinite(p)
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.sign(y[mask]) == np.sign(p[mask])))


def chronological_split(n: int, frac_train: float = 0.7, frac_val: float = 0.15):
    train_end = int(n * frac_train)
    val_end = int(n * (frac_train + frac_val))
    return slice(0, train_end), slice(train_end, val_end), slice(val_end, n)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a single model")
    parser.add_argument("--model", required=True, choices=list(MODEL_NAMES))
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)

    config = Config(seed=args.seed)
    if args.epochs is not None:
        config.lstm_epochs = args.epochs
    set_all_seeds(config.seed)

    path = config.processed_path(args.symbol)
    if not path.exists():
        raise SystemExit(f"missing {path}; run `python scripts/make_dataset.py` first")
    data = pd.read_parquet(path)
    if "target" not in data:
        raise SystemExit("processed data has no target column")
    feature_cols = [c for c in data.columns if c.startswith("f_")]
    X = data[feature_cols]
    y = data["target"]

    tr, va, te = chronological_split(len(data))
    model = build_model(args.model, config)
    model.fit(X.iloc[tr], y.iloc[tr], data["log_return"].iloc[tr], X.iloc[va], y.iloc[va])

    if args.model == "lstm" and model.loss_history_:
        print("epoch | train_loss | val_loss")
        for row in model.loss_history_:
            if row["epoch"] == 1 or row["epoch"] % 5 == 0 or row["epoch"] == len(model.loss_history_):
                print(f"{row['epoch']:5d} | {row['train_loss']:.6f} | {row['val_loss']:.6f}")
        first, best = model.loss_history_[0]["val_loss"], min(r["val_loss"] for r in model.loss_history_)
        print(f"val loss: first={first:.6f} best={best:.6f}")

    point, lower, upper = model.predict_interval(X.iloc[te], data["log_return"], alpha=0.9)
    y_true = y.iloc[te].to_numpy()
    print(
        f"{args.symbol} {args.model}: test rows={len(y_true)} "
        f"rmse={rmse(y_true, point):.6f} mae={mae(y_true, point):.6f} "
        f"dir_acc={directional_accuracy(y_true, point):.3f} "
        f"coverage90={coverage(y_true, lower, upper):.3f}"
    )

    ext = "pt" if args.model == "lstm" else "pkl"
    out = config.model_path(args.symbol, args.model, ext)
    model.save(out)
    meta = model.metadata()
    meta.update(
        {
            "symbol": args.symbol,
            "model": args.model,
            "artifact": str(out.relative_to(config.root)),
            "feature_names": list(X.columns),
            "train_rows": int(len(X.iloc[tr])),
            "val_rows": int(len(X.iloc[va])),
            "test_rows": int(len(y_true)),
            "test_rmse": float(rmse(y_true, point)),
            "test_mae": float(mae(y_true, point)),
            "test_directional_accuracy": float(directional_accuracy(y_true, point)),
            "test_coverage_90": float(coverage(y_true, lower, upper)),
        }
    )
    meta_path = config.models_dir / f"{args.symbol}_{args.model}.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(f"saved {out}\nsaved {meta_path}")


if __name__ == "__main__":
    main()

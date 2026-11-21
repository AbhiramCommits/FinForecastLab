"""Train final models on all available history and write servable artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from finforecast.config import Config
from finforecast.models.registry import build_model
from finforecast.utils.logging import get_logger
from finforecast.utils.seed import set_all_seeds

logger = get_logger(__name__)


def model_version(symbol: str, model: str, n_rows: int, train_end: str, seed: int) -> str:
    digest = hashlib.sha256(
        f"{symbol}|{model}|{n_rows}|{train_end}|{seed}".encode()
    ).hexdigest()[:10]
    return f"v1-{digest}"


def backtest_metrics(config: Config, symbol: str, model: str) -> dict | None:
    path = config.results_dir / "backtest_metrics.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    row = df[(df["symbol"] == symbol) & (df["model"] == model)]
    if row.empty:
        return None
    out = {}
    for key, value in row.iloc[0].to_dict().items():
        if isinstance(value, np.floating | float):
            out[key] = None if not np.isfinite(value) else float(value)
        elif isinstance(value, np.integer | int):
            out[key] = int(value)
        else:
            out[key] = value
    return out


def export_symbol(
    symbol: str,
    config: Config,
    models: list[str],
    val_size: int = 300,
) -> list[dict]:
    """Fit ``models`` on one symbol and write artifacts + metadata JSON."""
    data = pd.read_parquet(config.processed_path(symbol))
    feature_cols = [c for c in data.columns if c.startswith("f_")]
    X_all = data[feature_cols]
    returns_all = data["log_return"]
    trainable = data[data["target"].notna()]
    if len(trainable) < config.lookback + 80:
        raise ValueError(f"{symbol}: not enough trainable rows")

    val_size = max(20, min(val_size, len(trainable) // 5))
    train = trainable.iloc[:-val_size]
    val = trainable.iloc[-val_size:]
    train_end = train.index[-1].strftime("%Y-%m-%d")

    exported: list[dict] = []
    for model_name in models:
        set_all_seeds(config.seed)
        model = build_model(model_name, config)
        logger.info(
            "exporting %s/%s (train=%d val=%d features=%d)",
            symbol,
            model_name,
            len(train),
            len(val),
            len(feature_cols),
        )
        model.fit(
            X_all.loc[train.index],
            train["target"],
            returns_all,
            X_all.loc[val.index],
            val["target"],
        )
        model.set_context(X_all.iloc[:-1])
        point, lower, upper = model.predict_interval(X_all.iloc[[-1]], returns_all, 0.9)
        if not np.isfinite([point[0], lower[0], upper[0]]).all():
            raise RuntimeError(f"{symbol}/{model_name}: non-finite sanity forecast")

        ext = "pt" if model_name == "lstm" else "pkl"
        artifact = config.model_path(symbol, model_name, ext)
        model.save(artifact)

        version = model_version(symbol, model_name, len(train), train_end, config.seed)
        meta = {
            "symbol": symbol,
            "model": model_name,
            "version": version,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "artifact": str(artifact.relative_to(config.root)),
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "train_start": train.index[0].strftime("%Y-%m-%d"),
            "train_end": train_end,
            "as_of": X_all.index[-1].strftime("%Y-%m-%d"),
            "feature_names": feature_cols,
            "n_features": len(feature_cols),
            "horizon": int(config.horizon),
            "lookback": int(config.lookback),
            "seed": int(config.seed),
            "hyperparameters": model.metadata(),
            "sanity_forecast": {
                "point_return": float(point[0]),
                "lower_90": float(lower[0]),
                "upper_90": float(upper[0]),
                "last_close": float(data["close"].iloc[-1]),
            },
            "backtest_metrics": backtest_metrics(config, symbol, model_name),
        }
        (config.models_dir / f"{symbol}_{model_name}.json").write_text(
            json.dumps(meta, indent=2, default=str) + "\n"
        )
        exported.append(meta)
        logger.info(
            "%s/%s: point=%.6f interval=[%.6f, %.6f] -> %s",
            symbol,
            model_name,
            point[0],
            lower[0],
            upper[0],
            Path(artifact).name,
        )
    return exported


def write_registry(config: Config, all_meta: list[dict]) -> Path:
    registry = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "artifacts": [
            {
                "symbol": m["symbol"],
                "model": m["model"],
                "version": m["version"],
                "artifact": m["artifact"],
                "train_rows": m["train_rows"],
                "train_end": m["train_end"],
            }
            for m in all_meta
        ],
    }
    path = config.models_dir / "registry.json"
    path.write_text(json.dumps(registry, indent=2) + "\n")
    return path

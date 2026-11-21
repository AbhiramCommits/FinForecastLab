#!/usr/bin/env python
"""Build cleaned, feature-engineered datasets and diagnostics artifacts.

Usage::

    python scripts/make_dataset.py
    python scripts/make_dataset.py --symbols SPY,AAPL --offline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finforecast.config import Config  # noqa: E402
from finforecast.data.loader import load_dataset  # noqa: E402
from finforecast.features.build import (  # noqa: E402
    assert_no_lookahead,
    make_features,
)
from finforecast.features.preprocess import (  # noqa: E402
    clean_series,
    stationarity_report,
)
from finforecast.utils.logging import get_logger  # noqa: E402
from finforecast.utils.seed import set_all_seeds  # noqa: E402

logger = get_logger("finforecast.make_dataset")


def build_symbol(df: pd.DataFrame, symbol: str, config: Config) -> dict:
    clean, report = clean_series(df)
    stationarity = stationarity_report(clean["close"], name=symbol)
    X, y = make_features(clean, config)
    leakage_ok = assert_no_lookahead(clean, config)

    out = X.copy()
    out["target"] = y
    out["close"] = clean["close"].reindex(out.index)
    out["log_return"] = clean["log_return"].reindex(out.index)
    out.index.name = "date"
    out.to_parquet(config.processed_path(symbol))

    return {
        "symbol": symbol,
        "raw_rows": int(len(df)),
        "clean_rows": int(len(clean)),
        "feature_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "target_non_null": int(y.notna().sum()),
        "cleaning": report,
        "stationarity": stationarity,
        "no_lookahead": bool(leakage_ok),
        "features": list(X.columns),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build point-in-time features")
    parser.add_argument("--symbols", default="SPY,AAPL,TLT")
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="re-download raw data")
    args = parser.parse_args(argv)

    config = Config(
        tickers=tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip()),
        start=args.start,
        end=args.end,
        seed=args.seed,
    )
    if args.offline:
        import os

        os.environ["FINFORECAST_OFFLINE"] = "1"
    set_all_seeds(config.seed)

    symbols = list(config.tickers)
    missing = [s for s in symbols if not config.raw_path(s).exists()]
    if missing or args.refresh:
        load_dataset(config, symbols if args.refresh else missing)

    report: dict[str, dict] = {}
    stationarity: dict[str, dict] = {}
    for symbol in symbols:
        raw = pd.read_csv(config.raw_path(symbol), parse_dates=["date"], index_col="date")
        info = build_symbol(raw, symbol, config)
        report[symbol] = info
        stationarity[symbol] = info["stationarity"]
        logger.info(
            "%s: %d raw -> %d clean -> %d feature rows (%d features), lookahead=%s",
            symbol,
            info["raw_rows"],
            info["clean_rows"],
            info["feature_rows"],
            info["n_features"],
            "PASS" if info["no_lookahead"] else "FAIL",
        )

    config.results_dir.mkdir(parents=True, exist_ok=True)
    (config.results_dir / "preprocess_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (config.results_dir / "stationarity.json").write_text(
        json.dumps(stationarity, indent=2) + "\n"
    )
    print(
        f"wrote {len(report)} datasets -> {config.processed_dir}\n"
        f"wrote {config.results_dir / 'preprocess_report.json'}\n"
        f"wrote {config.results_dir / 'stationarity.json'}"
    )
    for symbol, info in report.items():
        print(
            f"  {symbol}: {info['feature_rows']} rows x {info['n_features']} features | "
            f"filled={info['cleaning']['n_missing_filled']} "
            f"clipped={info['cleaning']['n_outliers_clipped']} | "
            f"{info['stationarity']['verdict']}"
        )


if __name__ == "__main__":
    main()

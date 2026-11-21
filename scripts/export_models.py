#!/usr/bin/env python
"""Train final models on all available history and export servable artifacts.

Usage::

    python scripts/export_models.py
    python scripts/export_models.py --symbols SPY --models lstm,arima
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finforecast.config import MODEL_NAMES, Config  # noqa: E402
from finforecast.models.export import export_symbol, write_registry  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export final models for serving")
    parser.add_argument("--symbols", default="SPY,AAPL,TLT")
    parser.add_argument("--models", default=",".join(MODEL_NAMES))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--val-size", type=int, default=300)
    args = parser.parse_args(argv)

    config = Config(seed=args.seed)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    unknown = sorted(set(models) - set(MODEL_NAMES))
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")

    all_meta: list[dict] = []
    for symbol in symbols:
        all_meta.extend(export_symbol(symbol, config, models, args.val_size))
    write_registry(config, all_meta)
    print(f"exported {len(all_meta)} artifacts to {config.models_dir}")


if __name__ == "__main__":
    main()

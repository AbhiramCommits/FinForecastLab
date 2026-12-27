"""Data ingestion.

Sources are attempted in this order:

1. a local cache CSV in ``cache_dir`` (fully offline),
2. ``yfinance`` when installed and the network answers,
3. the Stooq daily CSV endpoint through ``httpx`` + pandas,
4. with ``--offline`` (or ``FINFORECAST_OFFLINE=1``) only: a deterministic
   synthetic regime-switching GBM.

If the real sources fail, loading stops with an error. Synthetic prices are never
used unless they were asked for.

The synthetic generator injects volatility clustering,
regime changes, jumps, missing-data gaps and extreme outliers so every
downstream stage (cleaning, winsorising, feature building, backtesting) is
exercised even with zero network access.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from finforecast.config import Config
from finforecast.utils.logging import get_logger

logger = get_logger(__name__)

STANDARD_COLUMNS = ["open", "high", "low", "close", "volume"]
_NETWORK_TIMEOUT = 5.0


# ---------------------------------------------------------------------------
# Standardisation helpers
# ---------------------------------------------------------------------------
def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase OHLCV columns, parse the index as dates, sort, de-duplicate."""
    df = df.copy()
    if isinstance(df.index, pd.DatetimeIndex):
        idx = pd.DatetimeIndex(df.index)
    else:
        first = df.columns[0]
        idx = pd.to_datetime(df[first], errors="coerce")
        df = df.drop(columns=[first])
    df = df.loc[~idx.isna()]
    idx = idx[~idx.isna()]
    # yfinance multi-index columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]) if isinstance(c, tuple) else str(c) for c in df.columns]
    rename = {c: str(c).strip().lower() for c in df.columns}
    df = df.rename(columns=rename)
    # Yahoo dates carry the exchange's time zone; the trading day is what counts.
    df.index = pd.DatetimeIndex(idx).tz_localize(None).normalize()
    df.index.name = "date"
    keep = [c for c in STANDARD_COLUMNS if c in df.columns]
    if "close" not in keep:
        raise ValueError("data source returned no close column")
    df = df[keep]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    numeric = df.select_dtypes(include=[np.number]).copy()
    for col in numeric.columns:
        numeric[col] = pd.to_numeric(numeric[col], errors="coerce")
    if "volume" not in numeric.columns:
        numeric["volume"] = np.nan
    return numeric


def _slice(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    out = df.loc[(df.index >= start_ts) & (df.index <= end_ts)]
    return out.copy()


# ---------------------------------------------------------------------------
# Source 1: local cache
# ---------------------------------------------------------------------------
def _from_cache(symbol: str, start: str, end: str, cache_dir: Path) -> pd.DataFrame | None:
    path = Path(cache_dir) / f"{symbol.upper()}.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        if df.empty:
            return None
        df = _standardize(df)
        df = _slice(df, start, end)
        if len(df) < 30:
            return None
        df.attrs["source"] = "cache"
        return df
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("cache read failed for %s: %s", symbol, exc)
        return None


# ---------------------------------------------------------------------------
# Source 2: yfinance
# ---------------------------------------------------------------------------
def _from_yfinance(symbol: str, start: str, end: str) -> pd.DataFrame | None:
    try:
        import yfinance as yf  # type: ignore
    except Exception:
        return None
    try:
        ticker = yf.Ticker(symbol)
        # Yahoo leaves out the end day itself.
        stop = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        raw = ticker.history(start=start, end=stop, auto_adjust=True, timeout=_NETWORK_TIMEOUT)
        if raw is None or raw.empty:
            return None
        df = _standardize(raw)
        df = _slice(df, start, end)
        if len(df) < 30:
            return None
        df.attrs["source"] = "yfinance"
        return df
    except Exception as exc:  # pragma: no cover - network dependent
        logger.info("yfinance unavailable for %s (%s)", symbol, type(exc).__name__)
        return None


# ---------------------------------------------------------------------------
# Source 3: Stooq
# ---------------------------------------------------------------------------
def _from_stooq(symbol: str, start: str, end: str) -> pd.DataFrame | None:
    url = f"https://stooq.com/q/d/l/?s={symbol.lower()}.us&i=d"
    try:
        import httpx

        resp = httpx.get(url, timeout=_NETWORK_TIMEOUT, follow_redirects=True)
        resp.raise_for_status()
        text = resp.text
        if "No data" in text or len(text) < 50:
            return None
        raw = pd.read_csv(io.StringIO(text))
        df = _standardize(raw)
        df = _slice(df, start, end)
        if len(df) < 30:
            return None
        df.attrs["source"] = "stooq"
        return df
    except Exception as exc:  # pragma: no cover - network dependent
        logger.info("stooq unavailable for %s (%s)", symbol, type(exc).__name__)
        return None


def _offline() -> bool:
    return os.environ.get("FINFORECAST_OFFLINE", "0") in {"1", "true", "yes"}


def fetch_series(
    symbol: str,
    start: str,
    end: str,
    cache_dir: str | Path,
) -> pd.DataFrame:
    """Return an OHLCV frame with a DatetimeIndex from the first working source.

    The chosen source is stored in ``df.attrs["source"]``.  Raises
    ``RuntimeError`` when no network source is reachable.
    """
    symbol = symbol.upper()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # A local cache is always preferred and works fully offline.
    cached = _from_cache(symbol, start, end, cache_dir)
    if cached is not None:
        return cached

    if _offline():
        raise RuntimeError("offline mode enabled: no cache and network sources skipped")

    for source_fn in (
        lambda: _from_yfinance(symbol, start, end),
        lambda: _from_stooq(symbol, start, end),
    ):
        df = source_fn()
        if df is not None and len(df) > 0:
            return df

    raise RuntimeError(f"no live source available for {symbol}")


# ---------------------------------------------------------------------------
# Synthetic fallback
# ---------------------------------------------------------------------------
def _symbol_seed(symbol: str, seed: int) -> int:
    return (int(seed) + zlib.crc32(symbol.upper().encode()) % 100_000) % (2**32 - 1)


def generate_synthetic_series(symbol: str, start: str, end: str, seed: int = 7) -> pd.DataFrame:
    """Deterministic regime-switching GBM with clustering, jumps and gaps.

    Properties
    ----------
    * three hidden regimes (calm bull, volatile bear, high-vol stress) with a
      persistent Markov transition matrix,
    * GARCH-like volatility clustering via an AR(1) log-variance process,
    * Poisson jumps with fat-tailed magnitudes,
    * NaN gaps (short trading halts) and a handful of extreme outliers.
    """
    rng = np.random.default_rng(_symbol_seed(symbol, seed))
    dates = pd.bdate_range(start=pd.Timestamp(start), end=pd.Timestamp(end))
    n = len(dates)
    if n < 100:
        raise ValueError("synthetic range too short")

    # --- regime chain -----------------------------------------------------
    mu_regime = np.array([0.00050, 0.00010, -0.00070])  # bull, calm, bear
    vol_regime = np.array([0.0070, 0.0105, 0.0170])
    transition = np.array(
        [
            [0.975, 0.020, 0.005],
            [0.015, 0.975, 0.010],
            [0.020, 0.030, 0.950],
        ]
    )
    regimes = np.zeros(n, dtype=int)
    regimes[0] = 1
    for t in range(1, n):
        regimes[t] = rng.choice(3, p=transition[regimes[t - 1]])

    # --- volatility clustering (AR(1) log variance) -----------------------
    h = np.zeros(n)
    for t in range(1, n):
        h[t] = 0.90 * h[t - 1] + 0.18 * rng.standard_normal()
    sigma = vol_regime[regimes] * np.exp(np.clip(h, -1.2, 1.2))

    # --- drift + diffusion + jumps ---------------------------------------
    mu = mu_regime[regimes]
    shocks = rng.standard_normal(n)
    jumps = (rng.random(n) < 0.003) * rng.standard_normal(n) * 0.030
    returns = mu + sigma * shocks + jumps

    # --- extreme outliers (fat fingers) ----------------------------------
    n_outliers = max(4, n // 400)
    outlier_idx = rng.choice(n, size=n_outliers, replace=False)
    returns[outlier_idx] *= rng.choice([-1.0, 1.0], size=n_outliers) * rng.uniform(4, 7, n_outliers)

    base_price = 60.0 + (_symbol_seed(symbol, 17) % 24_000) / 100.0
    close = base_price * np.exp(np.cumsum(returns))

    # --- OHLC + volume ----------------------------------------------------
    overnight = rng.standard_normal(n) * sigma * 0.35
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * np.exp(overnight[1:])
    spread = np.abs(rng.standard_normal(n)) * sigma * 0.6 + 0.0004
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = rng.lognormal(mean=14.2, sigma=0.45, size=n).astype(int)

    df = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume.astype(float),
        },
        index=dates,
    )
    df.index.name = "date"

    # --- missing-data gaps ------------------------------------------------
    n_gaps = max(3, n // 500)
    gap_starts = rng.choice(np.arange(10, n - 10), size=n_gaps, replace=False)
    for gs in gap_starts:
        length = int(rng.integers(1, 4))
        df.iloc[gs : gs + length, :] = np.nan

    df.attrs["source"] = "synthetic"
    return df


# ---------------------------------------------------------------------------
# Dataset orchestration
# ---------------------------------------------------------------------------
def load_dataset(config: Config, symbols: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Load every symbol, write raw CSVs and a provenance manifest."""
    symbols = [s.upper() for s in (symbols or list(config.tickers))]
    dataset: dict[str, pd.DataFrame] = {}
    provenance: dict[str, dict] = {}

    # Preserve provenance of symbols not requested in this invocation.
    if config.provenance_path.exists():
        try:
            provenance = json.loads(config.provenance_path.read_text())
        except json.JSONDecodeError:
            provenance = {}

    for symbol in symbols:
        used_source = "synthetic"
        cached = False
        prior = provenance.get(symbol, {})
        if not _offline() and prior.get("source") == "synthetic":
            config.raw_path(symbol).unlink(missing_ok=True)  # do not mistake it for real prices
        try:
            df = fetch_series(symbol, config.start, config.end, config.raw_dir)
            used_source = df.attrs.get("source", "cache")
            if used_source == "cache":
                cached = True
                # A local cache hit keeps the original provenance of the bytes
                # (synthetic / yfinance / stooq) rather than mislabelling it.
                used_source = prior.get("source", "cache")
        except RuntimeError:
            if not _offline():
                raise
            df = generate_synthetic_series(symbol, config.start, config.end, seed=config.seed)

        out_path = config.raw_path(symbol)
        df.to_csv(out_path)
        dataset[symbol] = df
        fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        provenance[symbol] = {
            "source": used_source,
            "cached_from_disk": cached,
            "synthetic_seed": config.seed if used_source == "synthetic" else None,
            "rows": int(len(df)),
            "start": df.index.min().strftime("%Y-%m-%d"),
            "end": df.index.max().strftime("%Y-%m-%d"),
            "fetched_at": prior.get("fetched_at", fetched_at) if cached else fetched_at,
            "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        }
        logger.info(
            "%s: %d rows | %s -> %s | source=%s",
            symbol,
            len(df),
            provenance[symbol]["start"],
            provenance[symbol]["end"],
            used_source,
        )

    config.provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    return dataset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download/cache market series")
    parser.add_argument("--symbols", default="SPY,AAPL,TLT")
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--offline", action="store_true", help="skip network, use synthetic data")
    args = parser.parse_args(argv)

    if args.offline:
        os.environ["FINFORECAST_OFFLINE"] = "1"

    config = Config(
        tickers=tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip()),
        start=args.start,
        end=args.end,
        seed=args.seed,
    )
    dataset = load_dataset(config)
    print(f"loaded {len(dataset)} series into {config.raw_dir}")
    for symbol, df in dataset.items():
        print(f"  {symbol}: {len(df)} rows ({df.index.min().date()} -> {df.index.max().date()})")


if __name__ == "__main__":
    main()

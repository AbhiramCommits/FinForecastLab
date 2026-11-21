"""Point-in-time feature construction.

Every feature at row ``t`` is computed from information available at the close
of day ``t`` (i.e. rows ``<= t``).  The target is the *next* ``horizon``-day
log return, built with ``shift(-horizon)`` and therefore never used as an
input.  :func:`assert_no_lookahead` enforces this at runtime by recomputing
features on a truncated history and comparing the last row.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from finforecast.config import Config
from finforecast.utils.logging import get_logger

logger = get_logger(__name__)

FEATURE_PREFIX = "f_"


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder smoothing via EWMA (alpha = 1/window)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.fillna(50.0)


def _parkinson_vol(df: pd.DataFrame, window: int = 21) -> pd.Series:
    ratio = np.log(df["high"] / df["low"]).replace([np.inf, -np.inf], np.nan)
    variance = (ratio**2).rolling(window).mean() / (4.0 * np.log(2.0))
    return np.sqrt(variance) * np.sqrt(252.0)


def make_features(df: pd.DataFrame, config: Config) -> tuple[pd.DataFrame, pd.Series]:
    """Build the feature matrix ``X`` and forward target ``y``.

    Parameters
    ----------
    df:
        Cleaned OHLCV frame with a ``log_return`` column and a regular
        business-day index (output of :func:`clean_series`).
    config:
        Supplies ``horizon`` (target horizon).

    Returns
    -------
    (X, y):
        ``X`` contains only backward-looking columns.  ``y`` is the
        ``horizon``-day forward log return and is NaN for the final
        ``horizon`` rows (those rows stay in ``X`` so walk-forward folds can
        hold them as context, but the engine never trains on a NaN target).
    """
    close = df["close"].astype(float)
    if "log_return" in df:
        ret = df["log_return"].astype(float)
    else:
        ret = np.log(close / close.shift(1))

    feats: dict[str, pd.Series] = {}

    # 1. Lagged log returns
    for lag in (1, 2, 3, 5, 10, 21):
        feats[f"ret_lag_{lag}"] = ret.shift(lag)

    # 2. Rolling return moments
    for window in (5, 10, 21, 63):
        feats[f"ret_mean_{window}"] = ret.rolling(window).mean()
        feats[f"ret_std_{window}"] = ret.rolling(window).std()

    # 3. Realised volatility (annualised)
    feats["realized_vol_21"] = ret.rolling(21).std() * np.sqrt(252.0)
    feats["realized_vol_63"] = ret.rolling(63).std() * np.sqrt(252.0)
    feats["vol_ratio_5_21"] = feats["ret_std_5"] / feats["ret_std_21"].replace(0.0, np.nan)

    # 4. Price z-scores vs rolling mean
    for window in (21, 63):
        mean = close.rolling(window).mean()
        std = close.rolling(window).std()
        feats[f"price_zscore_{window}"] = (close - mean) / std.replace(0.0, np.nan)

    # 5. RSI and momentum
    feats["rsi_14"] = _rsi(close, 14)
    for window in (21, 63):
        feats[f"momentum_{window}"] = close / close.shift(window) - 1.0

    # 6. Range-based volatility
    feats["range_vol_21"] = ((df["high"] - df["low"]) / close).rolling(21).mean()
    feats["parkinson_vol_21"] = _parkinson_vol(df, 21)

    # 7. Day-of-week one-hots (Mon..Fri; weekends never appear on a bday index)
    dow = df.index.dayofweek
    for i, day in enumerate(("mon", "tue", "wed", "thu", "fri")):
        feats[f"dow_{day}"] = pd.Series((dow == i).astype(float), index=df.index)

    X = pd.DataFrame(feats, index=df.index)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna(how="any")
    X.columns = [f"{FEATURE_PREFIX}{c}" for c in X.columns]

    target = np.log(close.shift(-config.horizon) / close).rename("target")
    y = target.loc[X.index]
    return X, y


# ---------------------------------------------------------------------------
# Leakage guard
# ---------------------------------------------------------------------------
def assert_no_lookahead(
    df: pd.DataFrame,
    config: Config,
    feature_builder: Callable[[pd.DataFrame, Config], tuple[pd.DataFrame, pd.Series]] = make_features,
    n_checks: int = 5,
    tol: float = 1e-9,
) -> bool:
    """Recompute features on truncated history and prove row-``t`` equality.

    For several checkpoints ``t`` the feature builder is re-run on
    ``df.iloc[: t + 1]``.  The last available feature row for date ``t`` must
    match the full-history row exactly (within ``tol``).  Any feature that
    peeks at the future — a centred rolling mean, a ``shift(-k)``, a
    full-sample scaler — changes when the future is removed and raises
    :class:`AssertionError`.
    """
    X_full, _ = feature_builder(df, config)
    if len(X_full) == 0:
        raise AssertionError("feature builder produced no rows")
    n = len(df)
    minimum_history = 80
    if n <= minimum_history:
        raise AssertionError("series too short for a meaningful leakage check")

    checkpoints = sorted(
        {
            int(round(n * frac))
            for frac in np.linspace(0.6, 0.99, n_checks)
        }
    )
    for t in checkpoints:
        t = min(max(t, minimum_history), n - 1)
        date = df.index[t]
        truncated = df.iloc[: t + 1]
        X_trunc, _ = feature_builder(truncated, config)
        if date not in X_trunc.index:
            raise AssertionError(
                f"look-ahead detected: feature row for {date.date()} disappears when the "
                "future is removed (a feature depends on future rows)"
            )
        full_row = X_full.loc[date]
        trunc_row = X_trunc.loc[date]
        if set(full_row.index) != set(trunc_row.index):
            raise AssertionError("feature schema changed under truncation")
        a = full_row.to_numpy(dtype=float)
        b = trunc_row.to_numpy(dtype=float)
        if not np.allclose(a, b, rtol=0.0, atol=tol, equal_nan=False):
            bad = [
                col
                for col, x, z in zip(full_row.index, a, b, strict=False)
                if not np.isclose(x, z, rtol=0.0, atol=tol, equal_nan=False)
            ]
            raise AssertionError(
                f"look-ahead detected at {date.date()}: features changed when the future "
                f"was removed -> {bad[:5]}"
            )
    logger.info("no-lookahead check passed (%d checkpoints)", len(checkpoints))
    return True


# ---------------------------------------------------------------------------
# Normalisation — fit on the training fold only
# ---------------------------------------------------------------------------
def normalize_fit(X: pd.DataFrame) -> StandardScaler:
    """Fit a ``StandardScaler`` on training rows only."""
    if len(X) == 0:
        raise ValueError("cannot fit a scaler on zero rows")
    return StandardScaler().fit(X.to_numpy(dtype=float))


def normalize_apply(scaler: StandardScaler, X: pd.DataFrame) -> pd.DataFrame:
    """Apply an already-fitted scaler, preserving index and columns."""
    out = scaler.transform(X.to_numpy(dtype=float))
    return pd.DataFrame(out, index=X.index, columns=X.columns)


def feature_columns(X: pd.DataFrame) -> list[str]:
    return list(X.columns)


def assert_same_features(expected: Iterable[str], X: pd.DataFrame) -> None:
    expected = list(expected)
    if expected != list(X.columns):
        missing = sorted(set(expected) - set(X.columns))
        extra = sorted(set(X.columns) - set(expected))
        raise ValueError(f"feature contract mismatch (missing={missing}, extra={extra})")

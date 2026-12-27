"""Cleaning, log-return transformation and stationarity diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

from finforecast.utils.logging import get_logger

logger = get_logger(__name__)


def to_log_returns(df: pd.DataFrame | pd.Series) -> pd.Series | pd.DataFrame:
    """Continuously-compounded returns ``log(P_t / P_{t-1})``.

    Pass a frame to receive a frame of log returns for its numeric columns;
    pass a series to receive a series.
    """
    if isinstance(df, pd.DataFrame):
        return np.log(df / df.shift(1))
    return np.log(df / df.shift(1)).rename("log_return")


def clean_series(
    df: pd.DataFrame,
    max_gap: int = 5,
    mad_k: float = 8.0,
    mad_window: int = 252,
    return_report: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Drop weekends, fill short gaps and winsorise return outliers.

    Parameters
    ----------
    df:
        Raw OHLCV frame with a DatetimeIndex.
    max_gap:
        Maximum consecutive missing trading days forward-filled.
    mad_k:
        Returns more than ``mad_k`` robust standard deviations from the rolling
        median are clipped.
    mad_window:
        Trailing window used for the point-in-time median/MAD cap.  A rolling
        cap means the cleaning rule at day ``t`` uses no future observations.

    Returns
    -------
    (clean_df, report):
        ``clean_df`` additionally contains a robust ``log_return`` column and
        has only days the market was open, positive prices
        and no NaNs.  The close/high/low/open prices are *not* rewritten by
        winsorisation; only the return column used for features is clipped.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("clean_series expects a DatetimeIndex")
    df = df.sort_index()
    original_rows = len(df)

    # 1. The feed's own dates are the calendar. A date that is absent was a market
    #    holiday: filling it would invent a day with a zero return. A date that is
    #    present without a price is a real gap and gets forward-filled.
    calendar = df.index[df.index.dayofweek < 5].unique()
    reindexed = df.reindex(calendar)
    n_missing_raw = int(reindexed.isna().sum().sum())

    filled = reindexed.ffill(limit=max_gap)
    n_missing_filled = int(n_missing_raw - filled.isna().sum().sum())
    # Leading NaNs (before the first observation) are dropped, not filled.
    filled = filled.dropna(how="all")
    filled = filled.ffill(limit=max_gap)
    # Any remaining interior holes (gap > max_gap) are dropped to keep the
    # series honest rather than inventing weeks of prices.
    filled = filled.dropna()

    for col in ("open", "high", "low", "close"):
        if col not in filled:
            filled[col] = filled["close"]
    if "volume" not in filled:
        filled["volume"] = np.nan
    filled["volume"] = filled["volume"].fillna(0.0)

    if (filled["close"] <= 0).any():
        raise ValueError("non-positive close prices cannot be log-transformed")

    # 2. Winsorise extreme log returns with a rolling, point-in-time MAD.
    #    The cap at day t uses only the trailing ``mad_window`` returns, so
    #    cleaning itself cannot peek at the future.  Prices are left untouched:
    #    the clipping only supplies a robust return series for feature
    #    construction, while the realised target keeps the true market return.
    ret = to_log_returns(filled["close"])
    trailing = ret.rolling(mad_window, min_periods=min(60, max(20, mad_window // 4)))
    median = trailing.median()
    robust_scale = (ret - median).abs().rolling(
        mad_window, min_periods=min(60, max(20, mad_window // 4))
    ).median() * 1.4826
    lower = median - mad_k * robust_scale
    upper = median + mad_k * robust_scale
    clipped = ret.clip(lower=lower, upper=upper)
    n_outliers = int((ret != clipped).sum())
    filled["log_return"] = clipped
    filled = filled.dropna(subset=["log_return"])

    # 3. Enforce a coherent OHLC shape after filling.
    filled["high"] = filled[["high", "open", "close"]].max(axis=1)
    filled["low"] = filled[["low", "open", "close"]].min(axis=1)

    total_cells = max(1, filled.shape[0] * filled.shape[1])
    report = {
        "rows_before": int(original_rows),
        "rows_after": int(len(filled)),
        "calendar_days": int(len(calendar)),
        "n_missing_filled": n_missing_filled,
        "n_missing_raw": n_missing_raw,
        "n_missing_remaining": int(filled.isna().sum().sum()),
        "n_outliers_clipped": n_outliers,
        "mad_k": float(mad_k),
        "mad_window": int(mad_window),
        "pct_missing_filled": round(100.0 * n_missing_filled / max(1, total_cells), 4),
        "pct_outliers_clipped": round(100.0 * n_outliers / max(1, len(filled) - 1), 4),
    }
    if return_report:
        logger.info(
            "cleaned %d -> %d rows | filled=%d clipped_outliers=%d",
            original_rows,
            len(filled),
            n_missing_filled,
            n_outliers,
        )
    return filled, report


@dataclass(frozen=True)
class StationarityResult:
    """ADF + KPSS result for one series."""

    adf_stat: float
    adf_pvalue: float
    kpss_stat: float
    kpss_pvalue: float
    n_obs: int

    @property
    def stationary(self) -> bool:
        # ADF rejects a unit root; KPSS fails to reject level stationarity.
        return bool(self.adf_pvalue < 0.05 and self.kpss_pvalue > 0.05)

    @property
    def verdict(self) -> str:
        return "stationary" if self.stationary else "non-stationary"

    def as_dict(self) -> dict:
        return {
            "adf_stat": round(float(self.adf_stat), 6),
            "adf_pvalue": float(self.adf_pvalue),
            "kpss_stat": round(float(self.kpss_stat), 6),
            "kpss_pvalue": float(self.kpss_pvalue),
            "n_obs": int(self.n_obs),
            "verdict": self.verdict,
        }


def _adf(x: pd.Series) -> tuple[float, float]:
    stat, pvalue, *_ = adfuller(x.dropna().to_numpy(), autolag="AIC")
    return float(stat), float(pvalue)


def _kpss(x: pd.Series) -> tuple[float, float]:
    import warnings

    with warnings.catch_warnings():
        # statsmodels warns when the statistic falls outside its lookup table;
        # the returned p-value (0.01 / 0.10) is still the documented bound.
        warnings.simplefilter("ignore")
        stat, pvalue, *_ = kpss(x.dropna().to_numpy(), regression="c", nlags="auto")
    return float(stat), float(pvalue)


def stationarity_report(series: pd.Series, name: str | None = None) -> dict:
    """Run ADF and KPSS on the raw price level and on log returns.

    Returns a JSON-serialisable dict with both statistics, p-values and a
    plain-language verdict for each transformation.
    """
    series = series.dropna().astype(float)
    if len(series) < 30:
        raise ValueError("need at least 30 observations for stationarity tests")
    returns = to_log_returns(series).dropna()

    level = StationarityResult(*_adf(series), *_kpss(series), n_obs=len(series))
    rets = StationarityResult(*_adf(returns), *_kpss(returns), n_obs=len(returns))
    return {
        "series": name or getattr(series, "name", "series"),
        "level": level.as_dict(),
        "log_returns": rets.as_dict(),
        "prices_nonstationary": not level.stationary,
        "returns_stationary": rets.stationary,
        "verdict": (
            f"prices {level.verdict}; log returns {rets.verdict}"
        ),
    }

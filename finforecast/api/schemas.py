"""Pydantic v2 request/response schemas for the prediction API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HistoryPoint(BaseModel):
    """One OHLCV observation supplied by the caller.

    ``open``/``high``/``low``/``volume`` are optional; when omitted a
    close-only proxy is used.  Supplying true OHLC keeps the range-based
    features on the same contract the model saw during training.
    """

    model_config = ConfigDict(extra="forbid")

    date: datetime
    close: float = Field(gt=0, description="Close price, strictly positive")
    open: float | None = Field(default=None, gt=0)
    high: float | None = Field(default=None, gt=0)
    low: float | None = Field(default=None, gt=0)
    volume: float | None = Field(default=None, ge=0)

    @field_validator("date")
    @classmethod
    def _naive_date(cls, value: datetime) -> datetime:
        return value.replace(tzinfo=None) if value.tzinfo else value

    def ohlc(self) -> dict:
        open_ = self.open or self.close
        high = max(self.high or max(open_, self.close), open_, self.close)
        low = min(self.low or min(open_, self.close), open_, self.close)
        return {
            "date": self.date,
            "open": open_,
            "high": high,
            "low": low,
            "close": self.close,
            "volume": self.volume if self.volume is not None else 0.0,
        }


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1, max_length=16)
    model: str = Field(default="lstm", min_length=1, max_length=32)
    horizon: int = Field(default=1, ge=1, le=21)
    alpha: float = Field(default=0.9, gt=0.0, lt=1.0)
    history: list[HistoryPoint] | None = Field(
        default=None,
        description="Optional OHLCV history. Omit to use the cached series.",
    )

    @field_validator("symbol")
    @classmethod
    def _upper_symbol(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("model")
    @classmethod
    def _lower_model(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("history")
    @classmethod
    def _unique_dates(cls, value: list[HistoryPoint] | None):
        if value is not None:
            dates = [p.date for p in value]
            if len(set(dates)) != len(dates):
                raise ValueError("history contains duplicate dates")
        return value


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requests: list[PredictRequest] = Field(min_length=1, max_length=100)


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    model: str
    as_of: str
    horizon: int
    point_forecast_return: float
    point_forecast_price: float
    lower: float
    upper: float
    alpha: float
    sigma: float
    signal: Literal["long", "short", "flat"]
    latency_ms: float
    model_version: str


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    version: str
    n_loaded: int
    loaded_models: list[str]


class ModelInfo(BaseModel):
    symbol: str
    model: str
    version: str
    train_rows: int
    train_end: str | None
    horizon: int
    metrics: dict | None = None


class ModelsResponse(BaseModel):
    models: list[ModelInfo]


class ErrorResponse(BaseModel):
    error: str
    detail: object | None = None
    status_code: int

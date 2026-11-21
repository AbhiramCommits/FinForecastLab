"""FastAPI application serving calibrated forecasts."""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

import finforecast
from finforecast.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ErrorResponse,
    HealthResponse,
    ModelsResponse,
    PredictRequest,
    PredictResponse,
)
from finforecast.api.service import (
    InvalidRequestError,
    ModelNotFoundError,
    ModelService,
)
from finforecast.utils.logging import get_logger

logger = get_logger("finforecast.api")

BUILD_VERSION = os.environ.get("FINFORECAST_BUILD", finforecast.__version__)


def _sanitize_json(value):
    """Replace non-finite floats so validation errors always serialise."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize_json(v) for v in value]
    return value


def create_app(service: ModelService | None = None) -> FastAPI:
    """Build the app; ``service`` may be injected for tests."""
    service = service or ModelService()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(
            "starting api version=%s loaded_models=%d",
            BUILD_VERSION,
            len(app.state.service.models),
        )
        yield
        logger.info("shutting down api")

    app = FastAPI(
        title="FinForecastLab",
        version=BUILD_VERSION,
        description=(
            "Point-in-time return forecasts with calibrated intervals from a "
            "walk-forward financial forecasting lab."
        ),
        lifespan=lifespan,
    )
    app.state.service = service

    # ------------------------------------------------------------------
    # Structured request logging
    # ------------------------------------------------------------------
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
        started = time.perf_counter()
        status_code = 500
        response = None
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.info(
                json.dumps(
                    {
                        "event": "http_request",
                        "request_id": request_id,
                        "method": request.method,
                        "path": request.url.path,
                        "status": status_code,
                        "duration_ms": round(elapsed_ms, 2),
                        "client": request.client.host if request.client else None,
                    }
                )
            )
            if response is not None:
                response.headers["X-Request-ID"] = request_id
                response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------
    @app.exception_handler(ModelNotFoundError)
    async def model_not_found(_: Request, exc: ModelNotFoundError):
        return JSONResponse(
            status_code=404,
            content=ErrorResponse(
                error="model_not_found", detail=str(exc), status_code=404
            ).model_dump(),
        )

    @app.exception_handler(InvalidRequestError)
    async def invalid_request(_: Request, exc: InvalidRequestError):
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error="invalid_request", detail=str(exc), status_code=422
            ).model_dump(),
        )

    @app.exception_handler(FileNotFoundError)
    async def artifact_missing(_: Request, exc: FileNotFoundError):
        return JSONResponse(
            status_code=404,
            content=ErrorResponse(
                error="artifact_missing", detail=str(exc), status_code=404
            ).model_dump(),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "error": "validation_error",
                "detail": _sanitize_json(jsonable_encoder(exc.errors())),
                "status_code": 422,
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error="http_error", detail=str(exc.detail), status_code=exc.status_code
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def unhandled_error(_: Request, exc: Exception):
        logger.exception("unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="internal_error",
                detail="internal server error",
                status_code=500,
            ).model_dump(),
        )

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        svc: ModelService = request.app.state.service
        return HealthResponse(
            status="ok",
            version=BUILD_VERSION,
            n_loaded=len(svc.models),
            loaded_models=[f"{symbol}:{model}" for symbol, model in svc.available()],
        )

    @app.get("/models", response_model=ModelsResponse)
    def models(request: Request) -> ModelsResponse:
        svc: ModelService = request.app.state.service
        return ModelsResponse(models=svc.model_infos())

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        svc: ModelService = request.app.state.service
        result = svc.predict_payload(
            payload.symbol,
            payload.model,
            payload.horizon,
            payload.alpha,
            payload.history,
        )
        return PredictResponse(**result)

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictResponse:
        svc: ModelService = request.app.state.service
        results = [
            PredictResponse(
                **svc.predict_payload(
                    item.symbol, item.model, item.horizon, item.alpha, item.history
                )
            )
            for item in payload.requests
        ]
        return BatchPredictResponse(results=results)

    @app.get("/backtest/summary")
    def backtest_summary(request: Request) -> dict:
        svc: ModelService = request.app.state.service
        return svc.backtest_summary()

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("finforecast.api.main:app", host="0.0.0.0", port=8000)

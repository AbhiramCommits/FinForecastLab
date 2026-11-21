#!/usr/bin/env python
"""Measure /predict latency over sequential requests against a live server.

Usage::

    python scripts/bench_api.py --base-url http://127.0.0.1:8011 --n 100
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark the prediction API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8011")
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--model", default="lstm")
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out", default=str(ROOT / "results" / "api_latency.json"))
    args = parser.parse_args(argv)

    base = args.base_url.rstrip("/")
    payload = {"symbol": args.symbol, "model": args.model, "alpha": args.alpha}
    wall_ms: list[float] = []
    server_ms: list[float] = []
    statuses: dict[str, int] = {}

    with httpx.Client(base_url=base, timeout=60.0) as client:
        health = client.get("/health")
        health.raise_for_status()
        for _ in range(args.warmup):
            client.post("/predict", json=payload)
        for _ in range(args.n):
            start = time.perf_counter()
            response = client.post("/predict", json=payload)
            elapsed = (time.perf_counter() - start) * 1000.0
            wall_ms.append(elapsed)
            body = response.json()
            statuses[str(response.status_code)] = statuses.get(str(response.status_code), 0) + 1
            if response.status_code == 200 and "latency_ms" in body:
                server_ms.append(float(body["latency_ms"]))

    result = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_url": base,
        "endpoint": "POST /predict",
        "request": payload,
        "warmup_requests": args.warmup,
        "n_requests": args.n,
        "status_codes": statuses,
        "api_version": health.json().get("version"),
        "client_latency_ms": _stats(wall_ms),
        "server_latency_ms": _stats(server_ms) if server_ms else None,
        "note": (
            "Sequential requests from one client to a local uvicorn process. "
            "client_latency_ms includes HTTP and feature construction; "
            "server_latency_ms is the value reported inside the response."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

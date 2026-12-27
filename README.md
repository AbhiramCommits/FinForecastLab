# FinForecastLab

Point-in-time financial forecasting, an embargoed walk-forward backtest, and a
FastAPI service that returns calibrated return forecasts with uncertainty
intervals.

## 1. What it does

FinForecastLab ingests daily OHLCV series, builds features that use only
information available at the close of each day, and compares a statistical
baseline (ARIMA/SARIMAX) with a PyTorch LSTM plus three honesty benchmarks
(random walk, drift, ridge regression). Every model is evaluated with a strict
expanding-window walk-forward backtest that leaves an embargo gap between
training and test data, then scored on both statistical error (RMSE, MAE, MAPE,
SMAPE, directional accuracy, information coefficient) and financial performance
(annualised return and volatility, Sharpe, Sortino, maximum drawdown, Calmar,
information ratio vs buy-and-hold, hit rate, turnover), with realised 80% and
95% interval coverage. The exported models are served over FastAPI with point
forecasts, calibrated intervals, a long/short/flat signal, and the backtest
metrics that justify — or fail to justify — using them.

The finance decision it supports is **position sizing under uncertainty**: a
forecast is only useful if its sign, magnitude, and uncertainty survive
transaction costs. The service returns the expected log return, the implied
price, a 90%-style interval at the caller's chosen coverage, an uncertainty
`sigma`, and a signal; the backtest reports what that rule would have earned
after 5 bp costs and whether it beat simply holding the asset.

> **Data note.** I could not reach a live market source when I ran this:
> `yfinance` was not installed and the Stooq CSV endpoint returned an HTTP error
> page. `data/raw/_provenance.json` therefore records `source: "synthetic"` for
> all three symbols (deterministic seed 7, regime-switching GBM with volatility
> clustering, jumps, gaps and injected outliers). The numbers below are a
> reproducible validation of the pipeline on that synthetic market — not
> evidence about real markets.

## 2. Why look-ahead bias matters

A backtest that uses tomorrow's close to build today's feature will look
brilliant and lose money. FinForecastLab enforces point-in-time construction at
four levels:

1. **Features are backward-looking.** Every feature at row `t` is built from
   rows `<= t`; the target is the forward `horizon`-day log return, created with
   `shift(-horizon)` and never used as an input. Winsorisation uses a trailing
   252-day median/MAD, so even the cleaning rule cannot see the future.
2. **Scaling is fold-local.** `normalize_fit` is called on training rows only;
   the test block is transformed with training statistics.
3. **The splitter embargoes the gap.** Folds are
   `train | validation | embargo | test`; the splitter asserts
   `max(train_idx) + embargo < min(test_idx)` for every fold, with
   `embargo = max(config.embargo, horizon) = 1` day. The LSTM's lookback window
   is given the rows immediately preceding the test block, never test rows.
4. **A runtime leakage test.** `assert_no_lookahead` re-runs the feature
   builder on a truncated history at several checkpoints and requires the last
   feature row to match the full-history row within `1e-9`. A deliberately
   leaky centred rolling mean is **caught** by `tests/test_leakage.py`, which
   fails if the guard ever stops working.

**Data actually used** (from `data/raw/_provenance.json` and
`results/preprocess_report.json`):

| Symbol | Source | Seed | Raw rows | Date range | Cleaned rows | Missing filled | Outliers clipped | Feature rows × features |
|---|---|---|---|---:|---|---:|---:|---:|---|
| SPY | synthetic | 7 | 3913 | 2010-01-01 → 2024-12-31 | 3912 | 70 (0.2982%) | 9 (0.2301%) | 3849 × 29 |
| AAPL | synthetic | 7 | 3913 | 2010-01-01 → 2024-12-31 | 3912 | 65 (0.2769%) | 9 (0.2301%) | 3849 × 29 |
| TLT | synthetic | 7 | 3913 | 2010-01-01 → 2024-12-31 | 3912 | 70 (0.2982%) | 7 (0.1790%) | 3849 × 29 |

`assert_no_lookahead` passed for all three symbols, and the cleaning/leakage
counts above are the real values written by `scripts/make_dataset.py`.

## 3. Architecture

```text
 data source (cache -> yfinance -> Stooq -> deterministic synthetic)
        |
        v
 finforecast/data/loader.py          raw OHLCV + data/raw/_provenance.json
        |
        v
 features/preprocess.py              business-day align, gap fill,
                                     trailing-MAD winsorise, ADF/KPSS
        |                                     |
        |                                     +--> results/stationarity.json
        v
 features/build.py                   29 causal features + forward target
        |                            assert_no_lookahead() hard check
        v
 backtest/splitter.py                train | val | embargo | test
        |                            expanding or rolling, hard embargo assert
        v
 models/                             naive, drift, ridge, ARIMA, LSTM
        |                            fit scalers/orders on train only;
        |                            early stopping on val; X_val never test
        v
 backtest/engine.py                  OOS predictions, 80/95 intervals,
        |                            sign+magnitude positions, 5 bp costs
        v
 backtest/metrics.py                 statistical + financial metrics,
        |                            realised interval coverage
        v
 results/backtest_metrics.csv        one row per model × symbol
 results/summary.json                best per metric, folds, timings
 results/equity_curves.csv           daily equity and drawdowns
 results/figures/*.png               equity, scatter, drawdown, coverage
 results/FINDINGS.md                 paragraph generated from the CSV
        |
        v
 models/export.py                    final fit on all history + metadata
        |                            (feature contract, scaler, seed, version)
        v
 api/service.py -> api/main.py       FastAPI /health /models /predict
        |                            /predict/batch /backtest/summary
        v
 Dockerfile + docker-compose.yml + GitHub Actions
```

### Modules

| Path | Responsibility |
|---|---|
| `finforecast/config.py` | Single dataclass `Config`: tickers, dates, horizon, lookback, fold sizes, embargo, seed, paths, model and trading hyper-parameters. |
| `finforecast/data/loader.py` | `fetch_series` (cache → yfinance → Stooq), deterministic `generate_synthetic_series`, `load_dataset` with provenance JSON, CLI. |
| `finforecast/features/preprocess.py` | `clean_series`, `to_log_returns`, `stationarity_report` (ADF + KPSS on levels and returns). |
| `finforecast/features/build.py` | `make_features` (lags 1/2/3/5/10/21, rolling moments 5/10/21/63, realised and range volatility, price z-scores, RSI-14, momentum 21/63, day-of-week one-hots), `assert_no_lookahead`, `normalize_fit`/`normalize_apply`. |
| `finforecast/backtest/splitter.py` | Embargoed expanding/rolling walk-forward splits with per-fold assertions. |
| `finforecast/backtest/engine.py` | Per-fold fit and OOS prediction, interval collection, position sizing, transaction costs, equity and drawdown. |
| `finforecast/backtest/metrics.py` | Every statistical and financial metric, plus `net_strategy_returns`. |
| `finforecast/models/base.py` | `Forecaster` ABC shared by all five models. |
| `finforecast/models/naive.py` | Random-walk and drift benchmarks. |
| `finforecast/models/linear.py` | Ridge on engineered features, `alpha` tuned on the fold's validation slice. |
| `finforecast/models/arima.py` | SARIMAX on log returns, AIC order grid on the training slice, refit per fold, rolling one-step forecasts by appending realised returns. |
| `finforecast/models/lstm.py` | CPU PyTorch LSTM, early stopping, fixed seed, MC-dropout intervals widened by validation residual quantiles. |
| `finforecast/models/calibration.py` | `empirical_interval`, `coverage`, `mean_interval_width`. |
| `finforecast/models/export.py` | Final-fit export with metadata and version hash. |
| `finforecast/api/` | Pydantic v2 schemas, `ModelService`, FastAPI app, structured logging, JSON error handling. |
| `scripts/` | Dataset build, single-model trainer, experiment grid, model export, API docs capture, latency benchmark. |

### The `Forecaster` interface

```python
class Forecaster(ABC):
    name: str

    def fit(self, X_train, y_train, series_train,
            X_val=None, y_val=None) -> "Forecaster": ...
    def predict(self, X, series) -> np.ndarray: ...
    def predict_interval(self, X, series, alpha=0.9) -> tuple[np.ndarray, ...]: ...
    def save(self, path) -> Path: ...
    @classmethod
    def load(cls, path) -> "Forecaster": ...
```

`X` is the raw (unscaled) point-in-time feature frame; each model that needs
scaling fits its own scaler on the training rows. `series` is the daily log
return history used by the time-series models. `alpha` is the nominal coverage
(0.9 → 90% interval). `set_context(rows)` lets the LSTM receive the contiguous
lookback window before a test block; other models ignore it.

## 4. How to run

### Local setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make install                 # pinned requirements, CPU PyTorch on macOS
```

### Full pipeline

```bash
make data                    # cache or download; synthetic fallback is automatic
make dataset                 # cleaning, stationarity, features, leakage checks
make experiments             # full grid: 5 models x 3 symbols, 18 folds each
make export                  # final models + metadata into models/
make api                     # uvicorn on http://127.0.0.1:8011
```

`make experiments` took **375.72 s** on my M3 MacBook Air for the complete grid
(`results/summary.json`); `make experiments-fast` is the CI-sized variant.

### Query the API

The request/response pairs below are copied from `docs/api_examples.md`, which
is generated by hitting a live server, not hand-written.

```bash
curl -s http://127.0.0.1:8011/health

curl -s -X POST http://127.0.0.1:8011/predict \
  -H 'Content-Type: application/json' \
  -d '{"symbol": "SPY", "model": "lstm", "horizon": 1, "alpha": 0.9}'
```

```json
{
  "symbol": "SPY",
  "model": "lstm",
  "as_of": "2024-12-31",
  "horizon": 1,
  "point_forecast_return": 0.00020964078430552036,
  "point_forecast_price": 512.7617751849469,
  "lower": -0.01788049004971981,
  "upper": 0.02287585474550724,
  "alpha": 0.9,
  "sigma": 0.01238904913100498,
  "signal": "long",
  "latency_ms": 57.129,
  "model_version": "v1-97e47b67b6"
}
```

Supplying your own history (130 OHLCV rows; `docs/history_request_example.json`)
uses the same feature contract:

```bash
curl -s -X POST http://127.0.0.1:8011/predict \
  -H 'Content-Type: application/json' \
  -d @docs/history_request_example.json
```

There is also `POST /predict/batch`, `GET /models`, and
`GET /backtest/summary`; full verbatim examples, including 404/422 error
bodies, are in `docs/api_examples.md`.

### Test and benchmark

```bash
make test                    # ruff + pytest; coverage gate 80%
python scripts/bench_api.py --base-url http://127.0.0.1:8011 --n 100
```

### Docker

```bash
docker build -t finforecastlab:latest .
docker run --rm -p 8011:8000 finforecastlab:latest
```

The image is `python:3.11-slim`, installs the CPU-only PyTorch wheel, runs as a
non-root user (`appuser`), builds the deterministic dataset and model artifacts
inside the image, and exposes port 8000 (mapped to 8011 above). A healthcheck
polls `GET /health`.

## 5. Results

All figures in this section come from the committed artifacts generated by the
full run: `results/backtest_metrics.csv`, `results/summary.json`,
`results/stationarity.json`, `results/api_latency.json`,
`results/test_report.txt`, and `results/FINDINGS.md`. The strategy is
sign-plus-magnitude sized, charged **5 bp per unit of position change**.

### 5.1 Walk-forward setup

| Item | Value |
|---|---:|
| Symbols | 3 (SPY, AAPL, TLT) |
| Models | 5 (naive, drift, ridge, ARIMA, LSTM) |
| Walk-forward folds per symbol | 18 |
| Out-of-sample trading days per model-symbol | 2268 |
| Pooled OOS observations per model | 6804 |
| Embargo | 1 day |
| Initial training rows | 1250 |
| Validation rows per fold | 300 |
| Test block / step | 126 / 126 days |
| Forecast horizon | 1 day |
| Transaction cost | 5 bp |

### 5.2 Every model × symbol

| Symbol | Model | RMSE | MAPE (%) | Directional acc. | IC (Spearman) | Sharpe | Max drawdown | IR vs buy & hold |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SPY | naive | 0.013153 | 100.000000 | 0.003527 | n/a | n/a | 0.000000 | -0.498230 |
| SPY | drift | 0.013246 | 139.234930 | 0.499559 | -0.009421 | -0.153400 | -0.268075 | -0.494915 |
| SPY | ridge | 0.013243 | 141.847556 | 0.509259 | 0.011397 | -0.325251 | -0.462961 | -0.558540 |
| SPY | arima | 0.013149 | 104.871374 | 0.509259 | 0.013641 | -0.121140 | -0.572070 | -0.465556 |
| SPY | lstm | 0.013184 | 123.698929 | 0.498677 | -0.001746 | -0.289954 | -0.455699 | -0.530699 |
| AAPL | naive | 0.013600 | 100.000000 | 0.003527 | n/a | n/a | 0.000000 | -0.401723 |
| AAPL | drift | 0.013703 | 159.201450 | 0.514550 | 0.003591 | 0.047514 | -0.263437 | -0.383833 |
| AAPL | ridge | 0.013711 | 163.121389 | 0.499559 | 0.007814 | -0.126943 | -0.468660 | -0.420203 |
| AAPL | arima | 0.013581 | 126.614911 | 0.493827 | 0.015452 | 0.065165 | -0.355939 | -0.317871 |
| AAPL | lstm | 0.013641 | 124.168418 | 0.505732 | -0.003555 | -0.376954 | -0.462938 | -0.536834 |
| TLT | naive | 0.011525 | 100.000000 | 0.006173 | n/a | n/a | 0.000000 | -0.760187 |
| TLT | drift | 0.011602 | 157.299627 | 0.503527 | -0.009097 | 0.102118 | -0.316598 | -0.760757 |
| TLT | ridge | 0.011579 | 171.667897 | 0.494709 | -0.004650 | 0.153914 | -0.298320 | -0.729967 |
| TLT | arima | 0.011520 | 141.678132 | 0.521164 | 0.010304 | 0.733360 | -0.271143 | -0.335195 |
| TLT | lstm | 0.011558 | 131.235373 | 0.500441 | -0.003612 | -0.133932 | -0.446095 | -1.019669 |

MAPE is computed on daily log returns, so near-zero denominators make its level
large; it is useful for ranking, not as an absolute percentage error. A zero
forecast (random walk) has 100% MAPE by construction and makes no directional
call, so its directional accuracy is ≈0 — both are properties of the definition,
not bugs.

Buy-and-hold over the same out-of-sample days:

| Symbol | Annualised return | Sharpe | Max drawdown |
|---|---:|---:|---:|
| SPY | 0.085525 | 0.498230 | -0.457453 |
| AAPL | 0.065597 | 0.401723 | -0.425779 |
| TLT | 0.130407 | 0.760187 | -0.271143 |

### 5.3 Best and worst per symbol

| Symbol | Best Sharpe (model, value) | Worst Sharpe (model, value) | Best RMSE (model, value) |
|---|---|---|---|
| SPY | arima, -0.121140 | ridge, -0.325251 | arima, 0.013149 |
| AAPL | arima, 0.065165 | lstm, -0.376954 | arima, 0.013581 |
| TLT | arima, 0.733360 | lstm, -0.133932 | arima, 0.011520 |

**Did the LSTM beat ARIMA or the random walk?** No, not on point error. Its RMSE
was 0.013184 / 0.013641 / 0.011558 for SPY / AAPL / TLT, versus ARIMA
0.013149 / 0.013581 / 0.011520 and random walk 0.013153 / 0.013600 / 0.011525
— the LSTM was the worst of the three on RMSE for every symbol. It beat ARIMA
on directional accuracy only for AAPL (0.505732 vs 0.493827). ARIMA beats the
random walk on RMSE by 0.000004–0.000019, which is a very thin margin; every
strategy's information ratio versus buy-and-hold is negative. The honest
reading is that next-day return signal is close to noise in this dataset, and
turnover costs turn most of it into losses. The LSTM's uncertainty layer still
works: its pooled 95% coverage is 0.9321.

### 5.4 Interval coverage (pooled across symbols, 6804 observations)

| Model | 80% nominal | 95% nominal |
|---|---:|---:|
| naive | 0.8006 | 0.9477 |
| drift | 0.8001 | 0.9486 |
| ridge | 0.7834 | 0.9297 |
| arima | 0.8523 | 0.9396 |
| lstm | 0.7897 | 0.9321 |

Coverage is measured, not assumed: the engine records both interval bands on
every out-of-sample day and `results/summary.json` pools them per model.
RMSE-based interval widths and per-symbol coverage are in
`results/backtest_metrics.csv`.

### 5.5 Stationarity diagnostics

| Symbol | Level ADF p | Level KPSS p | Price verdict | Return ADF p | Return KPSS p | Return verdict |
|---|---:|---:|---|---:|---:|---|
| SPY | 0.935572 | 0.010000 | non-stationary | 2.31e-30 | 0.100000 | stationary |
| AAPL | 0.588066 | 0.010000 | non-stationary | 0.000000 | 0.100000 | stationary |
| TLT | 0.995563 | 0.010000 | non-stationary | 0.000000 | 0.100000 | stationary |

Prices fail to reject a unit root (ADF) and reject level stationarity (KPSS);
log returns do the opposite. KPSS p-values of 0.01 and 0.10 are the lookup
table's bounds. Full statistics are in `results/stationarity.json`.

### 5.6 API latency and training cost

`POST /predict` over 100 sequential requests against local uvicorn on CPU
(`results/api_latency.json`, SPY/LSTM, 90% interval, 5 warm-up requests):

| Metric | Client wall-clock (ms) | Server-reported (ms) |
|---|---:|---:|
| mean | 48.497 | 46.673 |
| p50 | 46.755 | 45.057 |
| p95 | 57.989 | 54.553 |
| p99 | 79.039 | 76.943 |
| max | 106.544 | 104.698 |

Wall-clock training cost for the full grid, summed over the three symbols
(`results/summary.json`):

| Model | Seconds |
|---|---:|
| naive | 0.07 |
| drift | 0.11 |
| ridge | 2.95 |
| arima | 213.61 |
| lstm | 158.19 |
| **Total** | **375.72** |

### 5.7 Tests and CI

`make test` is green:

- **111 tests, 111 passed, 0 failed**
- Runtime **6.55 s** for pytest; **11.22 s** for `make test` including ruff
- Coverage **90.77%** of `finforecast/` (gate: 80%)
- Raw output: `results/test_report.txt`

GitHub Actions (`.github/workflows/ci.yml`) runs three jobs:

1. **test** — Python 3.11 matrix, pip cache, CPU PyTorch, `ruff check .`,
   `pytest --cov=finforecast --cov-report=term-missing --cov-fail-under=80`.
2. **smoke** — builds the synthetic dataset and runs
   `scripts/run_experiments.py --fast`, then uploads `results/` and
   `results_fast/`.
3. **docker** — builds the image, starts the container, waits for `/health`,
   and calls `/predict`.

### 5.8 Figures

![TLT strategy equity versus buy-and-hold](results/figures/TLT_equity.png)

![SPY forecast versus realised next-day return](results/figures/SPY_scatter.png)

![SPY realised interval coverage](results/figures/SPY_coverage.png)

## 6. Limitations and next steps

- **Transaction costs dominate.** At 5 bp per unit of position change, the
  high-turnover ridge and LSTM strategies bleed; the low-turnover ARIMA and
  drift variants survive better. Cost sensitivity (1/5/10/25 bp) is a natural
  next experiment, as is a no-trade deadband.
- **Synthetic data.** The loader's fallback makes the build fully reproducible
  offline, but it cannot tell us anything about real SPY/AAPL/TLT. Point the
  cache at real CSVs (or install `yfinance`) and re-run the identical pipeline;
  the provenance manifest will record the change.
- **Regime shifts.** A single expanding window adapts slowly to structural
  breaks. Rolling windows, regime-conditioned models, and volatility targeting
  are the obvious extensions; `Config.rolling_window` already supports the
  first.
- **No intraday data.** Close-to-close forecasts miss the intraday path where
  much of the risk and execution cost lives.
- **Single-asset strategy.** There is no portfolio construction, cross-asset
  hedging, or risk budgeting. The information ratio is measured against that
  asset's own buy-and-hold, not a diversified benchmark.
- **Horizon = 1.** The engine supports a longer target horizon, but overlapping
  returns would require adjusted standard errors and non-overlapping P&L
  accounting; only the 1-day case is validated end to end here.
- **Uncertainty calibration is empirical.** Residual quantiles are only as good
  as the validation slice; coverage is reported out-of-sample precisely so this
  can be checked rather than trusted.

## 7. Project layout

```text
FinForecastLab/
├── finforecast/
│   ├── config.py
│   ├── data/loader.py
│   ├── features/{preprocess,build}.py
│   ├── models/{base,naive,linear,arima,lstm,calibration,registry,export}.py
│   ├── backtest/{splitter,engine,metrics}.py
│   ├── api/{schemas,service,main}.py
│   └── utils/{seed,logging}.py
├── scripts/
│   ├── make_dataset.py
│   ├── train_single.py
│   ├── run_experiments.py
│   ├── export_models.py
│   ├── make_api_docs.py
│   └── bench_api.py
├── tests/                       # 9 test modules, 111 tests
├── data/raw/                    # CSVs + _provenance.json (generated)
├── data/processed/              # point-in-time parquet (generated)
├── models/                      # exported artifacts + metadata (generated)
├── results/
│   ├── backtest_metrics.csv
│   ├── summary.json
│   ├── stationarity.json
│   ├── preprocess_report.json
│   ├── api_latency.json
│   ├── test_report.txt
│   ├── equity_curves.csv
│   ├── FINDINGS.md
│   ├── figures/                 # 12 PNGs
│   └── predictions/             # per-day OOS predictions (generated)
├── docs/
│   ├── api_examples.md
│   ├── METRICS.md
│   └── history_request_example.json
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── requirements.txt
├── pyproject.toml
├── CONTRIBUTING.md
└── LICENSE
```

## License

MIT — see [LICENSE](LICENSE).

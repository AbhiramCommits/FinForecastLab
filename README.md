# FinForecastLab

Forecasts next-day returns and tests whether the forecasts are worth trading.
Five models run through a walk-forward backtest with an embargo and trading costs.
A FastAPI service returns forecasts with calibrated intervals.

I ran everything on the CPU of my M3 MacBook Air. The full grid took 215 s.

## Results on real prices

SPY, AAPL and TLT, daily, 2010-2024, from Yahoo Finance. Each model makes 2,142 out-of-sample
forecasts per symbol, from 2016-06-03 to 2024-12-05. Trades cost 5 basis points.

**No model beats the simple baselines.** The table compares each one with a zero forecast (error),
with always saying "up" (direction), and with holding the asset (Sharpe ratio after costs).

| Symbol | Model | Error vs zero forecast | p | Direction right | Always up | Sharpe | Hold | 95% interval of the Sharpe gap |
|---|---|---:|---:|---:|---:|---:|---:|---|
| SPY | ARIMA | -0.12% | 0.64 | 55.0% | 55.6% | 0.78 | 0.88 | -0.85 to 0.57 |
| SPY | LSTM | -0.24% | 0.34 | 52.7% | 55.6% | 0.51 | 0.88 | -0.89 to 0.12 |
| SPY | ridge | -0.04% | 0.94 | 52.3% | 55.6% | 0.43 | 0.88 | -1.20 to 0.17 |
| SPY | drift | +0.68% | 0.01 | 54.7% | 55.6% | -0.08 | 0.88 | -1.81 to -0.15 |
| AAPL | ARIMA | +0.14% | 0.50 | 54.0% | 53.9% | 0.78 | 1.12 | -0.74 to 0.05 |
| AAPL | LSTM | -0.08% | 0.63 | 52.3% | 53.9% | 0.51 | 1.12 | -1.19 to -0.04 |
| AAPL | ridge | +0.18% | 0.62 | 52.4% | 53.9% | 0.65 | 1.12 | -1.25 to 0.27 |
| AAPL | drift | +0.78% | 0.01 | 50.9% | 53.9% | 0.09 | 1.12 | -1.81 to -0.30 |
| TLT | ARIMA | +0.07% | 0.72 | 52.1% | 51.1% | -0.27 | -0.02 | -0.82 to 0.34 |
| TLT | LSTM | +0.12% | 0.44 | 52.2% | 51.1% | -0.21 | -0.02 | -0.97 to 0.49 |
| TLT | ridge | +0.90% | 0.03 | 50.2% | 51.1% | -0.38 | -0.02 | -1.07 to 0.37 |
| TLT | drift | +0.72% | 0.02 | 50.9% | 51.1% | 0.03 | -0.02 | -0.88 to 1.02 |

Where the error is lower than the zero forecast's, the difference is too small to tell from noise.
Where a model calls more days correctly than "always up", that is within noise too.
Source: `results/baseline_comparison.csv`, from `scripts/compare_baselines.py`.

The intervals hold up better, though all are a little too narrow at 95%:

| Model | 80% interval | 95% interval |
|---|---:|---:|
| zero forecast | 78.8% | 93.7% |
| drift | 78.8% | 93.6% |
| ridge | 78.5% | 93.1% |
| ARIMA | 83.0% | 93.5% |
| LSTM | 78.8% | 93.2% |

All metrics are in `results/backtest_metrics.csv`, and `docs/METRICS.md` defines them.

![SPY equity after costs](results/figures/SPY_equity.png)

## Pipeline self-test on a generated market

The first version of this repo only had generated prices. They still run in CI and in the Docker image,
because they need no download. They say nothing about real markets.

| Out-of-sample Sharpe | ARIMA real | ARIMA generated | LSTM real | LSTM generated |
|---|---:|---:|---:|---:|
| SPY | 0.78 | -0.12 | 0.51 | -0.29 |
| AAPL | 0.78 | 0.07 | 0.51 | -0.38 |
| TLT | -0.27 | 0.73 | -0.21 | -0.13 |

Real SPY and AAPL look better mainly because both rose for most of the period.
The files are in `results/synthetic/`.

Real prices also showed three faults in my code, now fixed:

- The Yahoo download always failed on a time-zone comparison, and the loader switched to generated
  prices without stopping. It now stops with an error unless `--offline` is given.
- The last day of the range was cut off.
- Market holidays were filled in as days with a zero return, about 140 per symbol.

## How it avoids looking ahead

- Features use only data up to the close of the same day. `assert_no_lookahead` rebuilds them on
  shortened histories and compares, and a test checks that it catches a leaking feature.
- Scalers, model orders and early stopping use training and validation rows only.
- Each fold is `train | validation | embargo | test`. The splitter checks the gap.

## What is and is not checked

- Checked: the look-ahead guard, fold boundaries, metrics against hand-worked values, the loader's
  failure behaviour, and that the baseline test finds a planted signal and rejects noise. 117 tests.
- Not checked: horizons longer than one day, order sizes, slippage, or taxes.
- Measured on generated prices only: the API's response time, 47 ms median and 58 ms at the 95th
  percentile over 100 requests (`results/synthetic/api_latency.json`).

## How to run

```bash
make install
make data          # real daily prices from Yahoo
make dataset       # cleaning, features, look-ahead check
make experiments   # full backtest
make compare       # baselines
make export api    # train the served models and start http://127.0.0.1:8011
make test
```

`docs/api_examples.md` shows every endpoint. The Docker image serves models trained on the generated
market: `make docker-build docker-run`.

I don't redistribute the prices. `data/raw/_provenance.json` has the source, fetch date, row count and
checksum of each file. Yahoo rescales old prices after every dividend, so a later download will have
other checksums.

## Limitations

- Three symbols, chosen with hindsight. Holding AAPL returned 32% a year over the test period.
- One fixed set of settings. I did not search for better ones on real data.
- One asset at a time, with no portfolio.
- The trade is assumed to happen at the same close that the forecast uses.

## What I learned

- TODO
- TODO
- TODO

# Metrics reference

Every number reported by FinForecastLab has one definition, implemented in
`finforecast/backtest/metrics.py` (statistical and financial) or
`finforecast/models/calibration.py` (intervals). This document is the
specification those implementations follow.

## Notation

| Symbol | Meaning |
|---|---|
| `y_t` | Realised `horizon`-day **log** return at row `t` (the target). |
| `ŷ_t` | Point forecast of `y_t`. |
| `r_t` | Realised **simple** return, `r_t = exp(y_t) - 1`. |
| `p_t` | Position set at the close of `t` (positive long, negative short). |
| `c` | One-way transaction cost in basis points (default 5 bp). |
| `n` | Number of valid observations. |
| `252` | Trading days per year. |

All metric functions drop rows where the actual or prediction is non-finite and
return `NaN` rather than inventing a value.

## Statistical metrics

### RMSE

\[
\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{t=1}^{n}(y_t-\hat y_t)^2}
\]

### MAE

\[
\mathrm{MAE} = \frac{1}{n}\sum_{t=1}^{n}|y_t-\hat y_t|
\]

### MAPE

\[
\mathrm{MAPE} = 100 \cdot \frac{1}{|\{t: |y_t| > 10^{-8}\}|}
\sum_{t: |y_t| > 10^{-8}} \left|\frac{y_t-\hat y_t}{y_t}\right|
\]

Near-zero actual returns are excluded instead of dividing by ~0. A zero forecast
therefore has MAPE = 100% for every non-zero return; this is an artefact of
percentage error on returns, not a model failure.

### SMAPE

\[
\mathrm{SMAPE} = 100 \cdot \frac{1}{n}\sum_{t=1}^{n}
\frac{2|y_t-\hat y_t|}{|y_t|+|\hat y_t|+10^{-12}}
\]

### Directional accuracy

\[
\mathrm{DA} = \frac{1}{n}\sum_{t=1}^{n}\mathbf{1}\left[\operatorname{sign}(y_t)
= \operatorname{sign}(\hat y_t)\right]
\]

A forecast of exactly zero has `sign = 0` and is counted as a miss unless the
actual is also exactly zero. A random-walk forecast therefore scores ≈0, which
is correct: it makes no directional call.

### Information coefficient (IC)

Spearman rank correlation between forecasts and realised returns:

\[
\mathrm{IC} = \rho_S(\hat y, y)
\]

It is scale-free and robust to outliers. `NaN` when either side is constant.

## Financial metrics

### Strategy returns and transaction costs

The position is set at the close of `t` from the forecast for `t → t+1`:

\[
\text{side}_t =
\begin{cases}
+1 & \hat y_t > \tau\\
-1 & \hat y_t < -\tau\\
0 & \text{otherwise}
\end{cases}
\qquad
p_t = \text{side}_t \cdot \min\left(1, \frac{|\hat y_t|}{2 s}\right)
\]

where `τ` is `config.signal_threshold` (default 0) and `s` is the standard
deviation of the model's **training** predictions (never test predictions).
The net strategy return is

\[
R_t = p_t r_t - |p_t - p_{t-1}| \cdot \frac{c}{10000},
\qquad p_{-1}=0.
\]

Costs are charged whenever the position changes, including entry from flat at
the start of the out-of-sample period.

### Annualised return

\[
R_{\text{ann}} = \left(\prod_{t=1}^{n}(1+R_t)\right)^{252/n}-1
\]

If the compounded growth is non-positive, the function returns `-1`.

### Annualised volatility

\[
\sigma_{\text{ann}} = \operatorname{std}(R_t, \text{ddof}=1)\sqrt{252}
\]

### Sharpe ratio

\[
\mathrm{Sharpe} = \frac{\overline{R_t - r_f/252}}
{\operatorname{std}(R_t-r_f/252,\text{ddof}=1)}\sqrt{252}
\]

`r_f = 0` by default. A flat strategy has zero standard deviation and returns
`NaN` (the ratio is undefined), not a fabricated zero.

### Sortino ratio

\[
\mathrm{Sortino} = \frac{\overline{R_t}}{\sqrt{\frac{1}{n}\sum_t \min(R_t,0)^2}}\sqrt{252}
\]

The downside deviation uses all observations, with positive returns contributing
zero.

### Maximum drawdown

Equity is \(E_t = \prod_{j\le t}(1+R_j)\). Then

\[
\mathrm{MDD} = \min_t\left(\frac{E_t}{\max_{j\le t} E_j}-1\right)
\]

It is **negative** by convention: `-0.25` means a 25% peak-to-trough loss. A flat
strategy has `MDD = 0`.

### Calmar ratio

\[
\mathrm{Calmar} = \frac{R_{\text{ann}}}{|\mathrm{MDD}|}
\]

`NaN` when `MDD = 0`.

### Information ratio (vs buy-and-hold)

\[
\mathrm{IR} = \frac{\overline{R_t - B_t}}
{\operatorname{std}(R_t-B_t,\text{ddof}=1)}\sqrt{252}
\]

where \(B_t = r_t\) is the buy-and-hold simple return on the same day. A
negative IR means the strategy underperformed simply holding the asset.

### Hit rate

\[
\mathrm{Hit} = \frac{1}{n}\sum_{t=1}^{n}\mathbf{1}[R_t > 0]
\]

### Turnover

\[
\mathrm{Turnover} = \frac{1}{n}\sum_{t=1}^{n}|p_t-p_{t-1}|,
\qquad p_{-1}=0
\]

Average absolute position change per trading day. It is the quantity that
multiplies transaction costs.

## Interval metrics

### Empirical interval

For residuals \(e = y - \hat y\) and nominal coverage \(\alpha\),

\[
\ell = Q_{(1-\alpha)/2}(e), \qquad u = Q_{(1+\alpha)/2}(e),
\]

and the forecast interval is \([\hat y + \ell,\ \hat y + u]\), clamped so it
always contains the point forecast. With fewer than 10 residuals a Gaussian band
`±z·std(e)` is used.

Model-specific intervals:

| Model | Interval source |
|---|---|
| naive, drift | Empirical quantiles of training residuals. |
| ridge | Empirical quantiles of validation residuals (scaler fitted on train). |
| ARIMA | SARIMAX forecast interval at significance `1-α`. |
| LSTM | Monte-Carlo dropout (50 stochastic passes) gives a mean and std; the half-width is `max(empirical residual half-width, z·MC std)`, centred on the MC mean adjusted by the residual median. |

### Coverage

\[
\mathrm{Coverage}(\alpha) = \frac{1}{n}\sum_{t=1}^{n}
\mathbf{1}[\ell_t \le y_t \le u_t]
\]

Reported at 80% and 95% nominal levels; `NaN` rows are ignored. A model is
"calibrated" only if its realised coverage is close to nominal out-of-sample —
which is why the README reports measured coverage rather than assuming it.

### Mean interval width

\[
\overline{W} = \frac{1}{n}\sum_{t=1}^{n}(u_t-\ell_t)
\]

## Evaluation protocol

- Folds: expanding window by default (`train | validation | embargo | test`),
  rolling optional.
- Embargo: `max(config.embargo, horizon)` trading days. Every split asserts
  `max(train) + embargo < min(test)`.
- The scaler, ridge `alpha`, ARIMA order, and LSTM early-stopping epoch are
  chosen using training and validation data only.
- ARIMA appends realised returns to its state-space filter as the test block
  advances, so a forecast at `t` uses returns through `t`, never beyond.
- The LSTM receives the contiguous lookback window immediately before the test
  block.

## Known caveats

1. **Overlapping horizons.** With `horizon > 1`, daily targets overlap; the
   current implementation reports daily P&L without an overlap correction, so
   only `horizon = 1` is validated end to end.
2. **Single asset.** IR is measured against that asset's buy-and-hold, not a
   diversified portfolio.
3. **Zero forecasts.** Random-walk MAPE and directional accuracy are degenerate
   by construction and are labelled as such.
4. **Synthetic data.** The committed artifacts were produced on a deterministic
   synthetic market because no live source was reachable; treat absolute levels
   as pipeline validation, not market evidence.

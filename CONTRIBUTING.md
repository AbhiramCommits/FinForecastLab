# Contributing

Thanks for improving FinForecastLab. The project is intentionally small: a
point-in-time pipeline, five forecasters, one backtest engine, and a serving
layer. Keep it that way.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make install
```

## Before opening a pull request

1. **Lint and test.**

   ```bash
   make lint
   make test        # coverage gate is 80%
   ```

2. **Regenerate artifacts if you touched the pipeline.** Results are committed
   because the README quotes them. Run the full pipeline, not a hand-edited CSV:

   ```bash
   make data
   make dataset
   make experiments
   make compare
   make export
   ```

   If you only changed serving code, `make export` plus
   `python scripts/bench_api.py` is enough.

3. **Keep point-in-time guarantees.** Any new feature must pass
   `assert_no_lookahead` on every symbol. Any new model must implement the
   `Forecaster` interface, fit its scaler on training rows only, and return
   finite point forecasts and intervals. Add a test that would fail if the model
   peeks at the future.

4. **Do not fabricate numbers.** README figures must come from a JSON/CSV
   artifact produced by a real run. If a number is not in an artifact, generate
   it instead of estimating it.

## Adding a forecaster

1. Subclass `Forecaster` in `finforecast/models/`.
2. Implement `fit`, `predict`, and (optionally) override `predict_interval`;
   the base class provides empirical residual-quantile intervals.
3. Register it in `finforecast/models/registry.py` and add it to `MODEL_NAMES`.
4. Add it to the tests that parametrize over `MODEL_NAMES`, and make sure
   `scripts/export_models.py` can save/load it.
5. If it uses a scaler, fit it on `X_train` only and store it on the instance so
   the API serves the same feature contract it was trained on.

## Code style

- Ruff is the formatter/linter (`ruff check . --fix`).
- Prefer explicit, typed functions and small modules.
- Log through `finforecast.utils.logging.get_logger`.
- Seeds go through `finforecast.utils.seed.set_all_seeds`.

## Reporting issues

Include the command you ran, the artifact or traceback, and the seed/commit.
Backtest differences are reproducible only when the seed, data provenance, and
fold configuration match.

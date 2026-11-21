#!/usr/bin/env python
"""Run every model on every symbol through the walk-forward backtest.

Artifacts
---------
results/backtest_metrics.csv   one row per model x symbol
results/summary.json           best model per metric, folds, OOS days, timings
results/equity_curves.csv      daily strategy + buy-and-hold equity
results/predictions/*.csv      per-day OOS forecasts, intervals, positions
results/figures/*.png          equity, scatter, drawdown, interval coverage
results/FINDINGS.md            paragraph generated from the metrics CSV

Usage::

    python scripts/run_experiments.py
    python scripts/run_experiments.py --fast
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finforecast.backtest.engine import run_backtest, save_result  # noqa: E402
from finforecast.config import MODEL_NAMES, Config  # noqa: E402
from finforecast.models.calibration import coverage  # noqa: E402
from finforecast.utils.logging import get_logger  # noqa: E402
from finforecast.utils.seed import set_all_seeds  # noqa: E402

logger = get_logger("finforecast.experiments")

LOWER_IS_BETTER = {"rmse", "mae", "mape", "smape"}
HIGHER_IS_BETTER = {
    "directional_accuracy",
    "information_coefficient",
    "sharpe",
    "sortino",
    "max_drawdown",  # negative by convention: closest to zero is best
    "calmar",
    "information_ratio",
    "hit_rate",
    "annualized_return",
}
ALL_RANKED = LOWER_IS_BETTER | HIGHER_IS_BETTER

PALETTE = {
    "naive": "#7f7f7f",
    "drift": "#bcbd22",
    "ridge": "#1f77b4",
    "arima": "#d62728",
    "lstm": "#2ca02c",
}


def fast_config(seed: int) -> Config:
    config = Config(seed=seed)
    config.initial_train = 900
    config.val_size = 200
    config.test_size = 378
    config.step = 378
    config.lstm_epochs = 5
    config.lstm_patience = 3
    config.mc_samples = 10
    config.arima_max_p = 1
    config.arima_max_q = 1
    return config


def _metric_best(rows: list[dict], metric: str) -> dict | None:
    valid = [r for r in rows if np.isfinite(float(r.get(metric, np.nan)))]
    if not valid:
        return None
    reverse = metric in HIGHER_IS_BETTER
    best = sorted(valid, key=lambda r: float(r[metric]), reverse=reverse)[0]
    return {
        "model": best["model"],
        "symbol": best["symbol"],
        "value": round(float(best[metric]), 6),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_figures(results_by_symbol: dict[str, list], output_dir: Path) -> list[Path]:
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})
    paths: list[Path] = []

    for symbol, results in results_by_symbol.items():
        # 1. Equity curves vs buy and hold
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for res in results:
            ax.plot(res.frame.index, res.frame["equity"], label=f"{res.model}", color=PALETTE.get(res.model))
        first = results[0].frame
        ax.plot(
            first.index,
            first["benchmark_equity"],
            label="buy & hold",
            color="black",
            linestyle="--",
            linewidth=1.4,
        )
        ax.set_title(f"{symbol}: walk-forward strategy equity (costs included)")
        ax.set_ylabel("Equity (start = 1.0)")
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        p = fig_dir / f"{symbol}_equity.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

        # 2. Prediction vs actual for the best-IC model
        ranked = [r for r in results if np.isfinite(r.metrics.get("information_coefficient", np.nan))]
        chosen = (
            sorted(ranked, key=lambda r: r.metrics["information_coefficient"], reverse=True)[0]
            if ranked
            else results[0]
        )
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        frame = chosen.frame
        ax.scatter(frame["pred"], frame["y_true"], s=7, alpha=0.55, color=PALETTE.get(chosen.model))
        lim = float(np.nanmax(np.abs(np.concatenate([frame["pred"], frame["y_true"]])))) * 1.05
        ax.plot([-lim, lim], [-lim, lim], color="black", linewidth=0.8, linestyle="--")
        ax.axhline(0, color="grey", linewidth=0.6)
        ax.axvline(0, color="grey", linewidth=0.6)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("Forecast next-day log return")
        ax.set_ylabel("Realised next-day log return")
        ax.set_title(
            f"{symbol}: {chosen.model} forecasts vs realised "
            f"(IC={chosen.metrics['information_coefficient']:.3f})"
        )
        fig.tight_layout()
        p = fig_dir / f"{symbol}_scatter.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

        # 3. Drawdowns
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for res in results:
            ax.plot(
                res.frame.index,
                res.frame["drawdown"] * 100,
                label=res.model,
                color=PALETTE.get(res.model),
                linewidth=1.2,
            )
        ax.plot(
            first.index,
            first["benchmark_drawdown"] * 100,
            label="buy & hold",
            color="black",
            linestyle="--",
            linewidth=1.2,
        )
        ax.set_title(f"{symbol}: drawdown")
        ax.set_ylabel("Drawdown (%)")
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        p = fig_dir / f"{symbol}_drawdown.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

        # 4. Interval coverage
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        models = [r.model for r in results]
        x = np.arange(len(models))
        width = 0.36
        cov80 = [r.metrics["coverage_80"] for r in results]
        cov95 = [r.metrics["coverage_95"] for r in results]
        ax.bar(x - width / 2, cov80, width, label="80% nominal", color="#4c72b0")
        ax.bar(x + width / 2, cov95, width, label="95% nominal", color="#dd8452")
        ax.axhline(0.8, color="#4c72b0", linestyle="--", linewidth=1)
        ax.axhline(0.95, color="#dd8452", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Realised coverage")
        ax.set_title(f"{symbol}: interval coverage out-of-sample")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = fig_dir / f"{symbol}_coverage.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

    return paths


# ---------------------------------------------------------------------------
# Narrative from the real CSV
# ---------------------------------------------------------------------------
def write_findings(rows: list[dict], summary: dict, path: Path) -> None:
    lines: list[str] = []
    for symbol in summary["symbols"]:
        srows = [r for r in rows if r["symbol"] == symbol]
        ranked = sorted(
            [r for r in srows if np.isfinite(float(r["sharpe"]))],
            key=lambda r: float(r["sharpe"]),
            reverse=True,
        )
        best = ranked[0]
        worst = ranked[-1] if len(ranked) > 1 else ranked[0]
        by_model = {r["model"]: r for r in srows}
        comparison = ""
        if {"lstm", "arima", "naive"} <= by_model.keys():
            lstm, arima, naive = by_model["lstm"], by_model["arima"], by_model["naive"]
            comparison = (
                f" The LSTM's RMSE was {float(lstm['rmse']):.5f} versus ARIMA "
                f"{float(arima['rmse']):.5f} and random walk {float(naive['rmse']):.5f}; "
                f"directional accuracy was {100 * float(lstm['directional_accuracy']):.1f}% for "
                f"the LSTM, {100 * float(arima['directional_accuracy']):.1f}% for ARIMA and "
                f"{100 * float(naive['directional_accuracy']):.1f}% for the random walk. "
                f"Realised 95% interval coverage was "
                f"{100 * float(lstm['coverage_95']):.1f}% (LSTM) and "
                f"{100 * float(arima['coverage_95']):.1f}% (ARIMA)."
            )
        lines.append(
            f"On {symbol}, **{best['model']}** had the best risk-adjusted result "
            f"(Sharpe {float(best['sharpe']):.2f}, annualised return "
            f"{100 * float(best['annualized_return']):.2f}%, max drawdown "
            f"{100 * float(best['max_drawdown']):.2f}%), while **{worst['model']}** was worst "
            f"(Sharpe {float(worst['sharpe']):.2f})." + comparison
        )

    coverage_txt = ", ".join(
        f"{model} {100 * v['coverage_80']:.1f}%/{100 * v['coverage_95']:.1f}%"
        for model, v in summary["coverage"].items()
    )
    paragraph = (
        f"Across {summary['folds']} walk-forward folds and {summary['oos_days']} out-of-sample "
        f"trading days per model-symbol pair (embargo {summary['embargo']} day(s), "
        f"{summary['transaction_cost_bps']:.0f} bp transaction costs), the ranking is "
        "unambiguous but not flattering: next-day return forecasts carry very little signal, "
        "so risk-adjusted performance is dominated by a few regimes and by turnover costs. "
        + " ".join(lines)
        + f" Pooled interval coverage was {coverage_txt} at the 80%/95% nominal levels. "
        "The random walk is the honest reference: any model that does not beat it on RMSE and "
        "directional accuracy has not learned a tradable edge, regardless of how its equity "
        "curve happens to look in this sample."
    )
    path.write_text("# Findings\n\n" + paragraph + "\n")


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the full experiment grid")
    parser.add_argument("--fast", action="store_true", help="CI-sized run (fewer folds/epochs)")
    parser.add_argument("--models", default=",".join(MODEL_NAMES))
    parser.add_argument("--symbols", default="SPY,AAPL,TLT")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--root", default=None, help="project root (data/models/results)")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    config = fast_config(args.seed) if args.fast else Config(seed=args.seed)
    if args.root:
        config.root = Path(args.root).resolve()
        config.__post_init__()
    config.tickers = tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip())
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    unknown = sorted(set(models) - set(MODEL_NAMES))
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")

    output_dir = Path(args.output_dir) if args.output_dir else (
        config.root / ("results_fast" if args.fast else "results")
    )
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)
    (output_dir / "predictions").mkdir(exist_ok=True)
    config.results_dir = output_dir
    config.figures_dir = output_dir / "figures"

    set_all_seeds(config.seed)
    logger.info(
        "experiment grid: %d models x %d symbols | folds/test=%d | fast=%s",
        len(models),
        len(config.tickers),
        config.test_size,
        args.fast,
    )

    started = time.perf_counter()
    rows: list[dict] = []
    results_by_symbol: dict[str, list] = {}
    timings: dict[str, float] = {m: 0.0 for m in models}
    pooled: dict[str, dict[str, list]] = {
        m: {"y": [], "lo80": [], "hi80": [], "lo95": [], "hi95": []} for m in models
    }

    for symbol in config.tickers:
        results_by_symbol[symbol] = []
        for model_name in models:
            logger.info("backtesting %s / %s", model_name, symbol)
            result = run_backtest(model_name, symbol, config, progress=False)
            result.metrics["symbol"] = symbol
            result.metrics["model"] = model_name
            rows.append(result.metrics_row())
            results_by_symbol[symbol].append(result)
            timings[model_name] += result.wall_clock_s
            save_result(result, config)
            frame = result.frame
            pooled[model_name]["y"].extend(frame["y_true"].tolist())
            pooled[model_name]["lo80"].extend(frame["lower80"].tolist())
            pooled[model_name]["hi80"].extend(frame["upper80"].tolist())
            pooled[model_name]["lo95"].extend(frame["lower95"].tolist())
            pooled[model_name]["hi95"].extend(frame["upper95"].tolist())
            logger.info(
                "%s/%s: Sharpe %.2f | RMSE %.5f | OOS %d days",
                symbol,
                model_name,
                result.metrics["sharpe"],
                result.metrics["rmse"],
                result.oos_days,
            )

    elapsed = time.perf_counter() - started
    metrics_df = pd.DataFrame(rows)
    metric_cols = [
        "model",
        "symbol",
        "fold_count",
        "oos_days",
        "rmse",
        "mae",
        "mape",
        "smape",
        "directional_accuracy",
        "information_coefficient",
        "annualized_return",
        "annualized_vol",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "information_ratio",
        "hit_rate",
        "turnover",
        "coverage_80",
        "coverage_95",
        "mean_interval_width_80",
        "mean_interval_width_95",
        "benchmark_annualized_return",
        "benchmark_sharpe",
        "benchmark_max_drawdown",
        "wall_clock_s",
    ]
    metrics_df = metrics_df[[c for c in metric_cols if c in metrics_df.columns]]
    metrics_df.to_csv(output_dir / "backtest_metrics.csv", index=False)

    equity_frames = []
    for symbol, results in results_by_symbol.items():
        for res in results:
            part = res.frame[["equity", "benchmark_equity", "drawdown", "benchmark_drawdown"]].copy()
            part["symbol"] = symbol
            part["model"] = res.model
            part.index.name = "date"
            equity_frames.append(part.reset_index())
    pd.concat(equity_frames).to_csv(output_dir / "equity_curves.csv", index=False)

    coverage_summary = {}
    for model_name, arrays in pooled.items():
        y = np.asarray(arrays["y"])
        coverage_summary[model_name] = {
            "coverage_80": round(float(coverage(y, arrays["lo80"], arrays["hi80"])), 4),
            "coverage_95": round(float(coverage(y, arrays["lo95"], arrays["hi95"])), 4),
            "n_obs": int(len(y)),
        }

    summary = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "fast": bool(args.fast),
        "seed": config.seed,
        "symbols": list(config.tickers),
        "models": models,
        "folds": int(metrics_df["fold_count"].max()),
        "folds_by_symbol": {
            s: int(g["fold_count"].iloc[0]) for s, g in metrics_df.groupby("symbol")
        },
        "oos_days": int(metrics_df["oos_days"].max()),
        "oos_days_total": int(metrics_df.groupby("model")["oos_days"].sum().max()),
        "embargo": int(max(config.embargo, config.horizon)),
        "horizon": int(config.horizon),
        "transaction_cost_bps": float(config.transaction_cost_bps),
        "initial_train": int(config.initial_train),
        "val_size": int(config.val_size),
        "test_size": int(config.test_size),
        "step": int(config.step),
        "wall_clock_s": round(elapsed, 2),
        "model_wall_clock_s": {m: round(v, 2) for m, v in timings.items()},
        "best_by_metric": {m: _metric_best(rows, m) for m in sorted(ALL_RANKED)},
        "best_model_per_symbol": {
            s: {
                "sharpe": _metric_best([r for r in rows if r["symbol"] == s], "sharpe"),
                "rmse": _metric_best([r for r in rows if r["symbol"] == s], "rmse"),
                "directional_accuracy": _metric_best(
                    [r for r in rows if r["symbol"] == s], "directional_accuracy"
                ),
                "information_ratio": _metric_best(
                    [r for r in rows if r["symbol"] == s], "information_ratio"
                ),
            }
            for s in config.tickers
        },
        "coverage": coverage_summary,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    if not args.no_figures:
        figures = make_figures(results_by_symbol, output_dir)
        logger.info("wrote %d figures to %s", len(figures), output_dir / "figures")
    write_findings(rows, summary, output_dir / "FINDINGS.md")

    print(metrics_df.to_string(index=False))
    print(f"\nartifacts written to {output_dir}")
    print(f"total wall clock: {elapsed:.1f}s")
    print(f"summary: {output_dir / 'summary.json'}")


def _with_results_dir(config: Config, output_dir: Path) -> Config:  # pragma: no cover
    """Point save_result at the chosen output directory without mutating config."""
    config.results_dir = output_dir
    return config


if __name__ == "__main__":
    main()

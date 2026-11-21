"""Central configuration for FinForecastLab.

Every script and module receives one :class:`Config` instance.  Defaults are
chosen so the whole pipeline (data -> features -> backtest -> API export) runs
on CPU in a few minutes with fixed seeds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Symbols span three distinct behaviours:
#   SPY  - broad equity index ETF
#   AAPL - single large-cap equity
#   TLT  - long-duration US Treasury bond proxy
DEFAULT_TICKERS: tuple[str, ...] = ("SPY", "AAPL", "TLT")


@dataclass
class Config:
    """Experiment configuration.

    Attributes
    ----------
    tickers:
        Symbols to ingest / model.
    start, end:
        Inclusive date bounds for the raw series.
    horizon:
        Forecast horizon in trading days (target is the next ``horizon``-day
        log return).
    lookback:
        Sequence length used by the LSTM.
    initial_train:
        Number of observations in the first walk-forward training window.
    val_size:
        Observations reserved at the end of each training window for model
        selection / early stopping (inside the training window, never touching
        the test block).
    test_size, step:
        Size of each out-of-sample test block and the step between folds.
    embargo:
        Gap in trading days between the end of train/val and the start of test.
        Must be >= ``horizon`` so the shifted target cannot leak.
    rolling_window:
        ``None`` -> expanding window; an int -> rolling training window.
    seed:
        Master seed for numpy / random / torch.
    """

    tickers: tuple[str, ...] = DEFAULT_TICKERS
    start: str = "2010-01-01"
    end: str = "2024-12-31"
    horizon: int = 1
    lookback: int = 24
    initial_train: int = 1250
    val_size: int = 300
    test_size: int = 126
    step: int = 126
    embargo: int = 1
    rolling_window: int | None = None
    seed: int = 7

    # Model hyper-parameters
    lstm_hidden: int = 32
    lstm_layers: int = 1
    lstm_dropout: float = 0.2
    lstm_epochs: int = 40
    lstm_patience: int = 6
    lstm_lr: float = 1e-4
    lstm_weight_decay: float = 1e-2
    lstm_batch_size: int = 128
    mc_samples: int = 50

    arima_max_p: int = 2
    arima_max_d: int = 1
    arima_max_q: int = 2

    ridge_alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)

    # Trading rule
    signal_threshold: float = 0.0
    transaction_cost_bps: float = 5.0

    # Paths (relative to repository root)
    root: Path = field(default_factory=lambda: Path.cwd())
    raw_dir: Path = field(init=False)
    processed_dir: Path = field(init=False)
    results_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    figures_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        self.raw_dir = self.root / "data" / "raw"
        self.processed_dir = self.root / "data" / "processed"
        self.results_dir = self.root / "results"
        self.models_dir = self.root / "models"
        self.figures_dir = self.results_dir / "figures"
        for directory in (
            self.raw_dir,
            self.processed_dir,
            self.results_dir,
            self.models_dir,
            self.figures_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def provenance_path(self) -> Path:
        return self.raw_dir / "_provenance.json"

    def raw_path(self, symbol: str) -> Path:
        return self.raw_dir / f"{symbol.upper()}.csv"

    def processed_path(self, symbol: str) -> Path:
        return self.processed_dir / f"{symbol.upper()}.parquet"

    def model_path(self, symbol: str, model: str, ext: str = "pkl") -> Path:
        return self.models_dir / f"{symbol.upper()}_{model}.{ext}"


# Model names used across backtests, API and artifacts.
MODEL_NAMES: tuple[str, ...] = ("naive", "drift", "ridge", "arima", "lstm")

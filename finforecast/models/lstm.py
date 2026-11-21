"""PyTorch LSTM forecaster with Monte-Carlo dropout intervals."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import norm
from torch.utils.data import DataLoader, TensorDataset

from finforecast.config import Config
from finforecast.features.build import normalize_apply, normalize_fit
from finforecast.models.base import Forecaster
from finforecast.models.calibration import empirical_interval
from finforecast.utils.seed import set_all_seeds


class _LSTMNet(nn.Module):
    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        # Explicit dropout keeps MC-dropout meaningful even with one layer.
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(self.drop(last)).squeeze(-1)


class LSTMForecaster(Forecaster):
    """Sequence model over engineered features, trained on CPU only.

    Input shape per sample is ``(lookback, n_features)``.  Training uses Adam,
    early stopping on the validation slice, and fixed seeds.  Intervals come
    from ``mc_samples`` stochastic dropout passes combined with empirical
    residual quantiles from the validation slice.
    """

    name = "lstm"

    def __init__(self, config: Config | None = None, seed: int = 7) -> None:
        super().__init__(seed=seed)
        self.config = config or Config()
        self.lookback = int(self.config.lookback)
        self.hidden = int(self.config.lstm_hidden)
        self.layers = int(self.config.lstm_layers)
        self.dropout = float(self.config.lstm_dropout)
        self.scaler_ = None
        self.net_: _LSTMNet | None = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.loss_history_: list[dict] = []
        self._tail_: np.ndarray | None = None
        self.best_val_loss_: float | None = None

    # ------------------------------------------------------------------
    def _sequence_windows(self, values: np.ndarray, targets: np.ndarray | None):
        n = len(values)
        if n < self.lookback:
            raise ValueError(f"need at least {self.lookback} rows to build sequences")
        seqs = np.stack([values[i - self.lookback + 1 : i + 1] for i in range(self.lookback - 1, n)])
        if targets is None:
            return seqs, None
        tgt = targets[self.lookback - 1 :]
        return seqs, tgt

    def _build_net(self, n_features: int) -> _LSTMNet:
        return _LSTMNet(n_features, self.hidden, self.layers, self.dropout)

    # ------------------------------------------------------------------
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        series_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> LSTMForecaster:
        set_all_seeds(self.seed)
        if len(X_train) < self.lookback + 30:
            raise ValueError("not enough training rows for LSTM")
        self.feature_names_ = list(X_train.columns)
        self.n_train_ = int(len(X_train))
        self.train_end_ = X_train.index.max().strftime("%Y-%m-%d")

        self.scaler_ = normalize_fit(X_train)
        Xtr = normalize_apply(self.scaler_, X_train).to_numpy(dtype=np.float32)
        ytr_raw = np.asarray(y_train, dtype=float)
        finite = np.isfinite(ytr_raw)
        self.y_mean_ = float(np.mean(ytr_raw[finite]))
        self.y_std_ = float(np.std(ytr_raw[finite])) or 1.0
        ytr = (ytr_raw - self.y_mean_) / self.y_std_

        seqs, tgts = self._sequence_windows(Xtr, ytr)
        mask = np.isfinite(tgts)
        seqs, tgts = seqs[mask], tgts[mask]

        has_val = X_val is not None and y_val is not None and len(X_val) > self.lookback
        if has_val:
            val_scaled = normalize_apply(self.scaler_, X_val).to_numpy(dtype=np.float32)
            context = Xtr[-self.lookback + 1 :] if self.lookback > 1 else np.empty((0, Xtr.shape[1]))
            combined = np.vstack([context, val_scaled])
            # Windows end at each validation row; targets align 1:1 with y_val.
            v_seqs = self._sequence_windows(combined, None)[0][-len(val_scaled) :]
            v_tgts = (np.asarray(y_val, dtype=float) - self.y_mean_) / self.y_std_
            v_mask = np.isfinite(v_tgts)
            v_seqs, v_tgts = v_seqs[v_mask], v_tgts[v_mask]
            if len(v_seqs) < 10:  # pragma: no cover - tiny validation folds
                has_val = False

        if not has_val:
            split = max(10, int(len(seqs) * 0.15))
            v_seqs, v_tgts = seqs[-split:], tgts[-split:]
            seqs, tgts = seqs[:-split], tgts[:-split]

        self.net_ = self._build_net(Xtr.shape[1])
        optimizer = torch.optim.Adam(
            self.net_.parameters(),
            lr=self.config.lstm_lr,
            weight_decay=self.config.lstm_weight_decay,
        )
        loss_fn = nn.MSELoss()

        train_ds = TensorDataset(torch.from_numpy(seqs), torch.from_numpy(tgts.astype(np.float32)))
        generator = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(
            train_ds,
            batch_size=self.config.lstm_batch_size,
            shuffle=True,
            generator=generator,
            drop_last=False,
        )
        Xv = torch.from_numpy(v_seqs.astype(np.float32))
        yv = torch.from_numpy(v_tgts.astype(np.float32))

        best_state = copy.deepcopy(self.net_.state_dict())
        best_val = np.inf
        patience = 0
        self.loss_history_ = []
        for epoch in range(self.config.lstm_epochs):
            self.net_.train()
            running = 0.0
            n_batches = 0
            for xb, yb in loader:
                optimizer.zero_grad()
                pred = self.net_(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                optimizer.step()
                running += float(loss.item())
                n_batches += 1
            train_loss = running / max(1, n_batches)

            self.net_.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(self.net_(Xv), yv).item())
            self.loss_history_.append(
                {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss}
            )
            if val_loss < best_val - 1e-7:
                best_val = val_loss
                best_state = copy.deepcopy(self.net_.state_dict())
                patience = 0
            else:
                patience += 1
                if patience >= self.config.lstm_patience:
                    break

        self.net_.load_state_dict(best_state)
        self.net_.eval()
        self.best_val_loss_ = None if not np.isfinite(best_val) else float(best_val)
        self._tail_ = Xtr[-self.lookback :].copy()
        self.train_dispersion_ = float(
            np.nanstd(self._raw_predict(seqs) * self.y_std_ + self.y_mean_)
        )

        # Validation residuals in return units for calibrated intervals.
        if len(v_seqs):
            val_pred = self._raw_predict(v_seqs) * self.y_std_ + self.y_mean_
            val_true = v_tgts * self.y_std_ + self.y_mean_
            self._set_residuals(val_true, val_pred)
        self.fitted_ = True
        return self

    # ------------------------------------------------------------------
    def _raw_predict(self, seqs: np.ndarray) -> np.ndarray:
        if self.net_ is None:
            raise RuntimeError("LSTMForecaster is not fitted")
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(torch.from_numpy(seqs.astype(np.float32)))
        return out.numpy().reshape(-1)

    def _build_prediction_sequences(self, X: pd.DataFrame) -> np.ndarray:
        if self.scaler_ is None or self._tail_ is None:
            raise RuntimeError("LSTMForecaster is not fitted")
        Xs = normalize_apply(self.scaler_, X[self.feature_names_]).to_numpy(dtype=np.float32)
        combined = np.vstack([self._tail_, Xs])
        return self._sequence_windows(combined, None)[0][-len(X) :]

    def set_context(self, X_context: pd.DataFrame) -> LSTMForecaster:
        """Replace the stored tail with the most recent pre-test rows."""
        if self.scaler_ is None:
            raise RuntimeError("LSTMForecaster is not fitted")
        if X_context is None or len(X_context) == 0:
            return self
        scaled = normalize_apply(self.scaler_, X_context[self.feature_names_])
        self._tail_ = scaled.iloc[-self.lookback :].to_numpy(dtype=np.float32)
        return self

    def predict(self, X: pd.DataFrame, series: pd.Series) -> np.ndarray:
        if len(X) == 0:
            return np.array([], dtype=float)
        seqs = self._build_prediction_sequences(X)
        return self._raw_predict(seqs) * self.y_std_ + self.y_mean_

    def predict_interval(
        self,
        X: pd.DataFrame,
        series: pd.Series,
        alpha: float = 0.9,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.predict_intervals(X, series, (alpha,))[float(alpha)]

    def predict_intervals(
        self,
        X: pd.DataFrame,
        series: pd.Series,
        alphas: tuple[float, ...] = (0.8, 0.95),
    ) -> dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if len(X) == 0:
            empty = np.array([], dtype=float)
            return {float(a): (empty, empty.copy(), empty.copy()) for a in alphas}
        if self.net_ is None:
            raise RuntimeError("LSTMForecaster is not fitted")
        seqs = self._build_prediction_sequences(X)
        tensor = torch.from_numpy(seqs.astype(np.float32))

        # Monte-Carlo dropout: deliberately keep dropout active and take
        # multiple stochastic passes.  The generator is reseeded so interval
        # sampling is reproducible.
        torch.manual_seed(self.seed)
        self.net_.train()
        samples = []
        with torch.no_grad():
            for _ in range(int(self.config.mc_samples)):
                out = self.net_(tensor).numpy().reshape(-1)
                samples.append(out * self.y_std_ + self.y_mean_)
        self.net_.eval()
        samples_arr = np.vstack(samples)
        mean = samples_arr.mean(axis=0)
        sigma = samples_arr.std(axis=0, ddof=0)

        out: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for alpha in alphas:
            alpha = float(alpha)
            z = float(norm.ppf(1.0 - (1.0 - alpha) / 2.0))
            if len(self.residuals_) >= 10:
                q_lo, q_hi = empirical_interval(self.residuals_, alpha)
                center = mean + (q_hi + q_lo) / 2.0
                half = np.maximum((q_hi - q_lo) / 2.0, z * sigma)
                lower, upper = center - half, center + half
            else:  # pragma: no cover - defensive
                lower, upper = mean - z * sigma, mean + z * sigma
            out[alpha] = (mean, lower, upper)
        return out

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.net_ is None:
            raise RuntimeError("cannot save an unfitted LSTM")
        payload = {
            "state_dict": self.net_.state_dict(),
            "n_features": len(self.feature_names_),
            "hidden": self.hidden,
            "layers": self.layers,
            "dropout": self.dropout,
            "lookback": self.lookback,
            "seed": self.seed,
            "scaler": self.scaler_,
            "y_mean": self.y_mean_,
            "y_std": self.y_std_,
            "residuals": self.residuals_,
            "tail": self._tail_,
            "feature_names": self.feature_names_,
            "train_end": getattr(self, "train_end_", None),
            "n_train": self.n_train_,
            "loss_history": self.loss_history_,
            "best_val_loss": self.best_val_loss_,
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(cls, path: str | Path, config: Config | None = None) -> LSTMForecaster:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = cls(config=config, seed=int(payload.get("seed", 7)))
        model.hidden = int(payload["hidden"])
        model.layers = int(payload["layers"])
        model.dropout = float(payload["dropout"])
        model.lookback = int(payload["lookback"])
        model.scaler_ = payload["scaler"]
        model.y_mean_ = float(payload["y_mean"])
        model.y_std_ = float(payload["y_std"])
        model.residuals_ = np.asarray(payload["residuals"], dtype=float)
        model._tail_ = np.asarray(payload["tail"], dtype=np.float32)
        model.feature_names_ = list(payload["feature_names"])
        model.train_end_ = payload.get("train_end")
        model.n_train_ = int(payload.get("n_train", 0))
        model.loss_history_ = list(payload.get("loss_history", []))
        model.best_val_loss_ = payload.get("best_val_loss")
        model.net_ = model._build_net(int(payload["n_features"]))
        model.net_.load_state_dict(payload["state_dict"])
        model.net_.eval()
        model.fitted_ = True
        return model

    def metadata(self) -> dict:
        meta = super().metadata()
        meta.update(
            {
                "lookback": self.lookback,
                "hidden": self.hidden,
                "layers": self.layers,
                "dropout": self.dropout,
                "best_val_loss": self.best_val_loss_,
                "epochs_run": len(self.loss_history_),
            }
        )
        return meta

"""Embargoed walk-forward splits.

Timeline of one fold (positions in the feature frame)::

    |<---------- train ---------->|<-- val -->|<- embargo ->|<-- test -->|
    0                       train_end-val_size      train_end        test_start

``embargo`` is at least the forecast horizon, so the last training target
(which looks ``horizon`` days ahead) cannot overlap the first test feature.
Every fold asserts ``max(train) + embargo < min(test)``.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def walk_forward_splits(
    index: pd.Index | int,
    initial_train: int,
    test_size: int,
    step: int,
    embargo: int,
    val_size: int = 0,
    rolling_window: int | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield ``(train_idx, val_idx, test_idx)`` positional arrays.

    Parameters
    ----------
    index:
        DatetimeIndex (or any index) of the feature frame, or its length.
    initial_train:
        Rows in the first training block (validation is carved *after* it).
    test_size, step:
        Out-of-sample block length and the stride between fold origins.
    embargo:
        Rows dropped between the end of validation and the start of test.
    val_size:
        Rows reserved for validation immediately before the embargo.
    rolling_window:
        ``None`` -> expanding window.  An integer -> fixed number of training
        rows (validation excluded) retained per fold.
    """
    n = len(index) if not isinstance(index, int | np.integer) else int(index)
    if test_size <= 0 or step <= 0:
        raise ValueError("test_size and step must be positive")
    if initial_train <= 0 or embargo < 0 or val_size < 0:
        raise ValueError("invalid split arguments")
    if embargo < 0:  # pragma: no cover - guarded above
        raise ValueError("embargo cannot be negative")

    fold = 0
    test_start = initial_train + val_size + embargo
    while test_start + test_size <= n:
        test_idx = np.arange(test_start, test_start + test_size)
        train_end = test_start - embargo  # exclusive
        val_idx = np.arange(train_end - val_size, train_end) if val_size else np.array([], dtype=int)
        if rolling_window is None:
            train_start = 0
        else:
            train_start = max(0, train_end - val_size - int(rolling_window))
        train_idx = np.arange(train_start, train_end - val_size)

        if len(train_idx) == 0:
            raise ValueError("empty training fold; increase initial_train")
        # The hard leakage guard.
        assert int(np.max(train_idx)) + embargo < int(np.min(test_idx)), (
            f"fold {fold}: embargo violated (train max {np.max(train_idx)}, "
            f"test min {np.min(test_idx)}, embargo {embargo})"
        )
        if val_size:
            assert len(val_idx) == val_size
            assert int(np.max(val_idx)) < int(np.min(test_idx))

        yield train_idx, val_idx, test_idx
        fold += 1
        test_start += step


def n_folds(
    n_obs: int,
    initial_train: int,
    test_size: int,
    step: int,
    embargo: int,
    val_size: int = 0,
) -> int:
    """Number of folds the splitter will produce (no iteration needed)."""
    first = initial_train + val_size + embargo
    if first + test_size > n_obs:
        return 0
    return 1 + (n_obs - test_size - first) // step

"""Walk-forward split tests: overlap, embargo, fold count, window type."""

from __future__ import annotations

import numpy as np
import pytest

from finforecast.backtest.splitter import n_folds, walk_forward_splits


def _splits(**kwargs):
    defaults = {
        "initial_train": 100,
        "test_size": 20,
        "step": 20,
        "embargo": 3,
        "val_size": 20,
    }
    defaults.update(kwargs)
    return list(walk_forward_splits(np.arange(300), **defaults))


def test_no_train_test_overlap_and_embargo_respected():
    for train, val, test in _splits():
        assert len(set(train) & set(test)) == 0
        assert len(set(val) & set(test)) == 0
        assert int(np.max(train)) + 3 < int(np.min(test))
        assert int(np.max(val)) < int(np.min(test))


def test_validation_sits_between_train_and_test():
    for train, val, test in _splits():
        assert len(val) == 20
        assert train[-1] + 1 == val[0]
        assert val[-1] + 3 + 1 == test[0]


def test_fold_count_matches_helper():
    splits = _splits()
    expected = n_folds(300, initial_train=100, test_size=20, step=20, embargo=3, val_size=20)
    assert len(splits) == expected == 8


def test_expanding_window_grows():
    lengths = [len(tr) for tr, _, _ in _splits()]
    assert lengths == sorted(lengths)
    assert lengths[-1] > lengths[0]


def test_rolling_window_is_constant():
    lengths = [len(tr) for tr, _, _ in _splits(rolling_window=80)]
    assert len(set(lengths)) == 1
    assert lengths[0] == 80


def test_last_test_block_stays_in_bounds():
    for _, _, test in _splits():
        assert test[-1] < 300
        assert len(test) == 20


def test_empty_when_not_enough_history():
    assert _splits(initial_train=500) == []


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        list(walk_forward_splits(np.arange(100), initial_train=10, test_size=0, step=5, embargo=1))
    with pytest.raises(ValueError):
        list(walk_forward_splits(np.arange(100), initial_train=10, test_size=5, step=0, embargo=1))
    with pytest.raises(ValueError):
        list(walk_forward_splits(np.arange(100), initial_train=0, test_size=5, step=5, embargo=1))


def test_zero_embargo_allows_adjacent_blocks():
    splits = list(
        walk_forward_splits(np.arange(100), initial_train=40, test_size=10, step=10, embargo=0, val_size=5)
    )
    for train, _val, test in splits:
        assert int(np.max(train)) < int(np.min(test))

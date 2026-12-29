"""Train and test splits for time series, with purging and an embargo.

Row t is a decision made at the close of t. Its outcome is known at the close of
``t + horizon``, so its label covers the steps after t up to ``t + horizon``. For a one-step
return the horizon is 1. ``n_samples`` counts the rows that have an outcome, which is
``len(prices) - horizon``.

A training row is purged when its label shares a step with the label of any test row. The
embargo then removes more rows next to the test block, because features built from trailing
windows still overlap after purging. Chapter 7 of Lopez de Prado's "Advances in Financial
Machine Learning" (Wiley, 2018) describes both for k-fold cross-validation.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

Split = tuple[np.ndarray, np.ndarray]


def walk_forward_splits(
    n_samples: int,
    *,
    train_size: int,
    test_size: int,
    step: int | None = None,
    horizon: int = 1,
    embargo: int = 0,
    expanding: bool = False,
) -> Iterator[Split]:
    """Yield ``(train_rows, test_rows)`` with every training label known before testing starts.

    With the default ``step`` of ``test_size`` the test blocks do not overlap, so their returns
    can be joined into one out-of-sample series. ``train_size`` rows always precede the gap of
    ``horizon - 1 + embargo`` rows. ``expanding=True`` starts each training set at row 0. A
    final block shorter than ``test_size`` is not used.
    """
    step = test_size if step is None else step
    _check(train_size=train_size, test_size=test_size, step=step, horizon=horizon)
    if embargo < 0:
        raise ValueError("embargo must not be negative")
    gap = horizon - 1 + embargo
    first_test = train_size + gap
    if first_test + test_size > n_samples:
        raise ValueError(
            f"{n_samples} samples are too few, one split needs {first_test + test_size}"
        )
    return (
        (
            np.arange(0 if expanding else start - gap - train_size, start - gap),
            np.arange(start, start + test_size),
        )
        for start in range(first_test, n_samples - test_size + 1, step)
    )


def purged_kfold_splits(
    n_samples: int, *, n_splits: int = 5, horizon: int = 1, embargo: int = 0
) -> Iterator[Split]:
    """Yield k contiguous test blocks and the training rows that do not overlap them.

    Training rows can come after the test block, so this suits model comparison and not a claim
    about how a strategy would have traded. The embargo applies after the test block.
    """
    _check(horizon=horizon)
    if not 2 <= n_splits <= n_samples:
        raise ValueError("n_splits must be between 2 and n_samples")
    if embargo < 0:
        raise ValueError("embargo must not be negative")
    rows = np.arange(n_samples)
    return (
        (
            rows[(rows + horizon <= test[0]) | (rows >= test[-1] + horizon + embargo)],
            test,
        )
        for test in np.array_split(rows, n_splits)
    )


def _check(**values):
    for name, value in values.items():
        if value < 1:
            raise ValueError(f"{name} must be at least 1")

"""Features that use only the past, and a check that catches the ones that do not.

Prices have shape (T, N). Row t of every feature uses rows 0 to t of the prices and nothing
later, so it is known at the close of t, when the weights for t to t+1 are chosen. Rows
without enough history are NaN.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def log_returns(prices) -> np.ndarray:
    """Log return from the close of t-1 to the close of t. Row 0 is NaN."""
    return momentum(prices, 1)


def momentum(prices, lookback: int) -> np.ndarray:
    """Log return over the last ``lookback`` steps."""
    prices = _as_prices(prices)
    _check_window(lookback, 1)
    out = np.full(prices.shape, np.nan)
    out[lookback:] = np.log(prices[lookback:] / prices[: max(len(prices) - lookback, 0)])
    return out


def rolling_volatility(prices, window: int) -> np.ndarray:
    """Sample standard deviation of the last ``window`` one-step log returns, not annualised."""
    prices = _as_prices(prices)
    _check_window(window, 2)
    out = np.full(prices.shape, np.nan)
    if len(prices) > window:
        returns = np.diff(np.log(prices), axis=0)
        out[window:] = sliding_window_view(returns, window, axis=0).std(axis=-1, ddof=1)
    return out


def rolling_zscore(prices, window: int) -> np.ndarray:
    """Distance of the log price from its mean over the last ``window`` rows, in deviations.

    The window includes row t. A flat window gives 0.
    """
    log_prices = np.log(_as_prices(prices))
    _check_window(window, 2)
    out = np.full(log_prices.shape, np.nan)
    if len(log_prices) >= window:
        windows = sliding_window_view(log_prices, window, axis=0)
        flat = np.ptp(windows, axis=-1) == 0
        std = np.where(flat, 1.0, windows.std(axis=-1, ddof=1))
        gap = log_prices[window - 1 :] - windows.mean(axis=-1)
        out[window - 1 :] = np.where(flat, 0.0, gap / std)
    return out


def rsi(prices, window: int = 14) -> np.ndarray:
    """Relative strength index with Wilder smoothing, from 0 to 100. A flat price gives 50."""
    prices = _as_prices(prices)
    _check_window(window, 1)
    out = np.full(prices.shape, np.nan)
    if len(prices) <= window:
        return out
    change = np.diff(prices, axis=0)
    gains, losses = np.clip(change, 0, None), np.clip(-change, 0, None)
    gain, loss = gains[:window].mean(axis=0), losses[:window].mean(axis=0)
    for t in range(window, len(prices)):
        if t > window:
            gain = (gain * (window - 1) + gains[t - 1]) / window
            loss = (loss * (window - 1) + losses[t - 1]) / window
        total = gain + loss
        out[t] = np.where(total == 0, 50.0, 100 * gain / np.where(total == 0, 1.0, total))
    return out


def expanding_standardize(values, min_periods: int = 20) -> np.ndarray:
    """Standardise row t with the mean and deviation of rows 0 to t.

    Standardising with statistics from the full sample is the common mistake this replaces,
    since those statistics contain the future. ``values`` has time on axis 0. NaN rows at the
    start are skipped, and a NaN later on is an error.
    """
    values = np.asarray(values, dtype=float)
    _check_window(min_periods, 2)
    if values.ndim < 1:
        raise ValueError("values needs a time axis")
    flat = values.reshape(len(values), -1)
    out = np.full(flat.shape, np.nan)
    for j, column in enumerate(flat.T):
        known = np.flatnonzero(np.isfinite(column))
        if not len(known):
            continue
        first = known[0]
        x = column[first:]
        if not np.isfinite(x).all():
            raise ValueError("values has a NaN or infinite entry after its warm-up rows")
        count = np.arange(1, len(x) + 1)
        # Welford's update, which avoids subtracting two large sums.
        mean, m2 = x[0], 0.0
        std = np.zeros(len(x))
        means = np.empty(len(x))
        means[0] = mean
        for i in range(1, len(x)):
            delta = x[i] - mean
            mean += delta / count[i]
            m2 += delta * (x[i] - mean)
            means[i] = mean
            std[i] = np.sqrt(m2 / i)
        z = np.where(std > 0, (x - means) / np.where(std > 0, std, 1.0), 0.0)
        z[: min_periods - 1] = np.nan
        out[first:, j] = z
    return out.reshape(values.shape)


def stack_features(*features) -> np.ndarray:
    """Stack F arrays of shape (T, N) into one array of shape (T, N, F)."""
    return np.stack([np.asarray(f, dtype=float) for f in features], axis=-1)


def assert_causal(
    feature: Callable[[np.ndarray], np.ndarray], prices, *, n_checks: int = 20, atol: float = 1e-9
) -> None:
    """Raise AssertionError if ``feature`` reads prices later than the row it describes.

    The feature is recomputed on truncated histories. If row t changes when the rows after t
    disappear, row t was using them.
    """
    prices = _as_prices(prices)
    full = np.asarray(feature(prices), dtype=float)
    if len(full) != len(prices):
        raise AssertionError("the feature must return one row per price row")
    for end in np.unique(np.linspace(1, len(prices), n_checks, dtype=int)):
        partial = np.asarray(feature(prices[:end]), dtype=float)
        same = np.isclose(partial, full[:end], rtol=1e-9, atol=atol, equal_nan=True)
        if not same.all():
            row = int(np.argmin(same.reshape(end, -1).all(axis=1)))
            raise AssertionError(f"row {row} changes when prices after row {end - 1} are removed")


def _as_prices(prices):
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 2:
        raise ValueError("prices must have shape (T, N)")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("prices must be finite and positive")
    return prices


def _check_window(window, smallest):
    if window < smallest:
        raise ValueError(f"the window must be at least {smallest}")

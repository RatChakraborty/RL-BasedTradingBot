"""Simple strategies that an agent has to beat before it is interesting.

Each function takes prices of shape (T, N) and returns target weights of the same shape. Row t
uses prices up to and including the close of t and is meant to earn the return from t to t+1.
Absolute weights sum to at most 1, and rows without enough history hold cash.

DeMiguel, Garlappi and Uppal (2009), https://doi.org/10.1093/rfs/hhm075, found that none of 14
optimised portfolios consistently beat equal weights out of sample. Moskowitz, Ooi and
Pedersen (2012), https://doi.org/10.1016/j.jfineco.2011.11.003, study the momentum rule.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def buy_and_hold(prices, initial_weights=None) -> np.ndarray:
    """Buy once and never trade again.

    The targets follow the drift of the holdings, so a backtest sees no turnover after row 0.
    ``initial_weights`` defaults to 1/N each. Any remainder below 1 stays in cash.
    """
    prices = _as_prices(prices)
    n = prices.shape[1]
    initial = np.full(n, 1 / n) if initial_weights is None else np.asarray(initial_weights, float)
    if initial.shape != (n,) or not (initial >= 0).all() or initial.sum() > 1 + 1e-12:
        raise ValueError("initial_weights must be N weights at or above 0 that sum to at most 1")
    value = initial * prices / prices[0]
    return value / (value.sum(axis=1, keepdims=True) + 1 - initial.sum())


def equal_weight(prices) -> np.ndarray:
    """Rebalance to 1/N at every step."""
    prices = _as_prices(prices)
    return np.full(prices.shape, 1 / prices.shape[1])


def inverse_volatility(prices, window: int = 60) -> np.ndarray:
    """Weights in proportion to one over the volatility of the last ``window`` log returns.

    A row holds cash if any asset had no volatility at all over the window.
    """
    prices = _as_prices(prices)
    _check_window(window, 2)
    weights = np.zeros(prices.shape)
    if len(prices) > window:
        returns = np.diff(np.log(prices), axis=0)
        windows = sliding_window_view(returns, window, axis=0)
        moved = (np.ptp(windows, axis=-1) > 0).all(axis=1)
        inverse = 1 / windows[moved].std(axis=-1, ddof=1)
        weights[np.flatnonzero(moved) + window] = inverse / inverse.sum(axis=1, keepdims=True)
    return weights


def time_series_momentum(prices, lookback: int = 252, *, allow_short: bool = True) -> np.ndarray:
    """Hold 1/N of each asset, long if it rose over ``lookback`` steps and short if it fell.

    This is the sign rule only. The paper also scales each position by its volatility.
    """
    prices = _as_prices(prices)
    _check_window(lookback, 1)
    signal = np.zeros(prices.shape)
    signal[lookback:] = np.sign(prices[lookback:] - prices[: max(len(prices) - lookback, 0)])
    return _signal_to_weights(signal, allow_short)


def moving_average_crossover(
    prices, fast: int = 20, slow: int = 100, *, allow_short: bool = True
) -> np.ndarray:
    """Hold 1/N of each asset, long while its fast average is above its slow one, else short."""
    prices = _as_prices(prices)
    _check_window(fast, 1)
    if fast >= slow:
        raise ValueError("fast must be smaller than slow")
    signal = np.zeros(prices.shape)
    if len(prices) >= slow:
        windows = sliding_window_view(prices, slow, axis=0)
        gap = windows[..., -fast:].mean(axis=-1) - windows.mean(axis=-1)
        # Averages of equal prices can differ in the last bits, which is not a signal.
        tiny = 1e-12 * windows.max(axis=-1)
        signal[slow - 1 :] = np.where(np.abs(gap) > tiny, np.sign(gap), 0.0)
    return _signal_to_weights(signal, allow_short)


def random_weights(prices, *, seed=None, hold: int = 1) -> np.ndarray:
    """Long, flat or short 1/N of each asset at random, redrawn every ``hold`` steps.

    Run it with many seeds to see how good a strategy with no skill can look.
    """
    prices = _as_prices(prices)
    _check_window(hold, 1)
    rng = np.random.default_rng(seed)
    draws = rng.integers(-1, 2, size=(-(-len(prices) // hold), prices.shape[1]))
    return np.repeat(draws, hold, axis=0)[: len(prices)] / prices.shape[1]


def _signal_to_weights(signal, allow_short):
    if not allow_short:
        signal = np.maximum(signal, 0)
    return signal / signal.shape[1]


def _as_prices(prices):
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 2 or not len(prices):
        raise ValueError("prices must have shape (T, N)")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("prices must be finite and positive")
    return prices


def _check_window(window, smallest):
    if window < smallest:
        raise ValueError(f"the window must be at least {smallest}")

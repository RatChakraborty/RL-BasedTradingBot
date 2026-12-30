"""Vectorised backtest of a table of target weights.

``weights[t]`` is chosen at the close of t and earns the return from t to t+1, so the caller
must not shift anything. The last row of weights earns nothing and is not traded.

Between trades the held weights drift with prices. At row t the book trades from the drifted
weights to ``weights[t]`` and pays ``|change| * cost_bps / 10000`` of equity per asset before
the return is earned. With c the summed cost and g the weighted return, equity is multiplied
by ``(1 - c) * (1 + g)``. The first row trades from cash. Cash earns nothing, short positions
pay no borrowing fee and the final position is not sold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BacktestResult:
    """Per-step arrays have shape (T - 1,), where entry t covers the step from t to t+1."""

    equity: np.ndarray  # Shape (T,). Starts at 1.
    returns: np.ndarray  # After costs.
    gross_returns: np.ndarray  # Before costs.
    costs: np.ndarray  # Fraction of equity paid at the close of t.
    turnover: np.ndarray  # Sum of absolute weight changes at the close of t.
    trades: np.ndarray  # Signed weight changes, shape (T - 1, N).
    ruined_at: int | None  # First step that lost all equity. Later entries are zero.


def run_backtest(prices, weights, *, cost_bps=0.0) -> BacktestResult:
    """Run target ``weights`` of shape (T, N) against ``prices`` of shape (T, N).

    ``cost_bps`` is a scalar, shape (N,) or shape (T, N).
    """
    prices = np.asarray(prices, dtype=float)
    weights = np.asarray(weights, dtype=float)
    cost_bps = np.asarray(cost_bps, dtype=float)
    if prices.ndim != 2 or len(prices) < 2:
        raise ValueError("prices must have shape (T, N) with at least two rows")
    if weights.shape != prices.shape:
        raise ValueError(f"weights have shape {weights.shape} but prices have {prices.shape}")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("prices must be finite and positive")
    if not np.isfinite(weights[:-1]).all():
        raise ValueError("weights must be finite, use 0 for no position")
    if not np.isfinite(cost_bps).all() or (cost_bps < 0).any():
        raise ValueError("cost_bps must be finite and must not be negative")

    target = weights[:-1]
    asset_returns = prices[1:] / prices[:-1] - 1
    gross = (target * asset_returns).sum(axis=1)

    # What each row's target has drifted to by the next close. A step that loses everything
    # has no meaningful drift, and nothing after it counts.
    growth = np.where(1 + gross > 0, 1 + gross, 1.0)[:, None]
    drifted = target * (1 + asset_returns) / growth
    held = np.vstack([np.zeros(prices.shape[1]), drifted[:-1]])

    trades = target - held
    costs = (np.abs(trades) * np.broadcast_to(cost_bps, prices.shape)[:-1] / 1e4).sum(axis=1)
    factor = (1 - costs) * (1 + gross)

    ruined = (gross <= -1) | (costs >= 1)
    ruined_at = int(np.argmax(ruined)) if ruined.any() else None
    if ruined_at is not None:
        factor[ruined_at] = 0.0
        after = slice(ruined_at + 1, None)
        factor[after] = 1.0
        gross[after] = costs[after] = 0.0
        trades[after] = 0.0

    return BacktestResult(
        equity=np.concatenate([[1.0], np.cumprod(factor)]),
        returns=factor - 1,
        gross_returns=gross,
        costs=costs,
        turnover=np.abs(trades).sum(axis=1),
        trades=trades,
        ruined_at=ruined_at,
    )

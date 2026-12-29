"""Performance numbers from a series of simple per-step returns of shape (T,).

``periods`` is the number of steps per year, 252 for daily bars on US stocks and 365 for daily
crypto bars. A metric that is not defined, such as the Sharpe ratio of a constant series, is
NaN and never zero or infinity.

The Sharpe ratio is annualised with the square root of ``periods``. That is only right when
returns are not serially correlated. Lo (2002), https://doi.org/10.2469/faj.v58.n4.2453, shows
how far off it can be otherwise.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Drawdown(NamedTuple):
    """``depth`` is a positive fraction. Rows index the equity curve, whose row 0 is the start."""

    depth: float
    peak: int
    trough: int


def equity_curve(returns) -> np.ndarray:
    """Equity after each step, starting at 1. Shape (T + 1,)."""
    return np.concatenate([[1.0], np.cumprod(1 + _as_returns(returns))])


def total_return(returns) -> float:
    return float(equity_curve(returns)[-1] - 1)


def annual_return(returns, periods: float = 252) -> float:
    """Compound growth rate per year."""
    returns = _as_returns(returns)
    return float(equity_curve(returns)[-1] ** (periods / len(returns)) - 1)


def annual_volatility(returns, periods: float = 252) -> float:
    returns = _as_returns(returns)
    return float(returns.std(ddof=1) * np.sqrt(periods)) if len(returns) > 1 else np.nan


def sharpe_ratio(returns, periods: float = 252, risk_free: float = 0.0) -> float:
    """Annualised mean excess return over its sample deviation. ``risk_free`` is per step."""
    excess = _as_returns(returns) - risk_free
    if len(excess) < 2 or np.ptp(excess) == 0:
        return np.nan
    return float(excess.mean() / excess.std(ddof=1) * np.sqrt(periods))


def sortino_ratio(returns, periods: float = 252, target: float = 0.0) -> float:
    """Like the Sharpe ratio but divided by the root mean square of shortfalls below target.

    The mean square runs over all steps, not only the losing ones.
    """
    excess = _as_returns(returns) - target
    downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2))
    return float(excess.mean() / downside * np.sqrt(periods)) if downside > 0 else np.nan


def max_drawdown(returns) -> Drawdown:
    """Largest fall from a running peak, counting the starting equity as a peak."""
    equity = equity_curve(returns)
    peaks = np.maximum.accumulate(equity)
    loss = 1 - equity / peaks
    trough = int(np.argmax(loss))
    peak = int(np.argmax(equity[: trough + 1]))
    return Drawdown(float(loss[trough]), peak, trough)


def calmar_ratio(returns, periods: float = 252) -> float:
    """Annual return over maximum drawdown."""
    depth = max_drawdown(returns).depth
    return annual_return(returns, periods) / depth if depth > 0 else np.nan


def hit_rate(returns) -> float:
    """Share of winning steps among the steps that won or lost something."""
    returns = _as_returns(returns)
    active = returns != 0
    return float((returns > 0).sum() / active.sum()) if active.any() else np.nan


def expected_shortfall(returns, level: float = 0.05) -> float:
    """Mean loss over the worst ``level`` share of steps, as a positive number for a loss.

    At least one step is used, and the count is rounded up.
    """
    if not 0 < level <= 1:
        raise ValueError("level must lie in (0, 1]")
    ordered = np.sort(_as_returns(returns))
    count = max(1, int(np.ceil(level * len(ordered) - 1e-9)))
    return float(-ordered[:count].mean())


def summarize(returns, periods: float = 252) -> dict[str, float]:
    """All of the above in one dictionary."""
    return {
        "total_return": total_return(returns),
        "annual_return": annual_return(returns, periods),
        "annual_volatility": annual_volatility(returns, periods),
        "sharpe": sharpe_ratio(returns, periods),
        "sortino": sortino_ratio(returns, periods),
        "max_drawdown": max_drawdown(returns).depth,
        "calmar": calmar_ratio(returns, periods),
        "hit_rate": hit_rate(returns),
        "expected_shortfall_5pct": expected_shortfall(returns),
    }


def _as_returns(returns):
    returns = np.asarray(returns, dtype=float)
    if returns.ndim != 1 or not len(returns):
        raise ValueError("returns must have shape (T,) with at least one entry")
    if not np.isfinite(returns).all():
        raise ValueError("returns must be finite")
    if (returns < -1).any():
        raise ValueError("a simple return cannot be below -1")
    return returns

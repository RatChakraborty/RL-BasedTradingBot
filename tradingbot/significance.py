"""Is a backtested Sharpe ratio more than luck?

Returns have shape (T,). Sharpe ratios in this module are per step and never annualised,
because the formulas need them that way. Divide an annual figure by the square root of the
steps per year before passing it in.

Sources:
    Politis and Romano (1994), "The Stationary Bootstrap",
        https://doi.org/10.1080/01621459.1994.10476870
    Bailey and Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier",
        https://doi.org/10.21314/JOR.2012.255
    Bailey and Lopez de Prado (2014), "The Deflated Sharpe Ratio",
        https://doi.org/10.3905/jpm.2014.40.5.094
"""

from __future__ import annotations

import math
from collections.abc import Callable
from statistics import NormalDist
from typing import NamedTuple

import numpy as np

_NORMAL = NormalDist()


class Interval(NamedTuple):
    estimate: float
    low: float
    high: float


def sharpe(returns) -> float:
    """Mean over sample deviation, per step. NaN if the returns are constant."""
    returns = _as_returns(returns)
    if np.ptp(returns) == 0:
        return math.nan
    return float(returns.mean() / returns.std(ddof=1))


def stationary_bootstrap_rows(n: int, *, mean_block: float, rng) -> np.ndarray:
    """One resample of the rows 0 to n-1, made of runs with a geometric length.

    Each run starts at a random row and wraps round from the last row to the first. Runs of
    ``mean_block`` rows on average carry the serial dependence that drawing single rows loses.
    """
    if n < 1 or mean_block < 1:
        raise ValueError("n and mean_block must be at least 1")
    fresh = rng.random(n) < 1 / mean_block
    fresh[0] = True
    starts = rng.integers(n, size=n)
    position = np.arange(n)
    run_start = np.maximum.accumulate(np.where(fresh, position, 0))
    return (starts[run_start] + position - run_start) % n


def bootstrap_interval(
    returns,
    statistic: Callable[[np.ndarray], float] = sharpe,
    *,
    mean_block: float = 20,
    n_resamples: int = 2000,
    level: float = 0.95,
    seed=None,
) -> Interval:
    """Percentile interval for a statistic of dependent returns.

    ``returns`` has shape (T,) or (T, K), and ``statistic`` receives resampled rows. Two columns
    are resampled together, so passing a strategy next to its benchmark with
    ``lambda x: sharpe(x[:, 0]) - sharpe(x[:, 1])`` compares them on the same days.

    Try more than one ``mean_block``. It should be longer than the memory of the returns.
    """
    returns = np.asarray(returns, dtype=float)
    if returns.ndim not in (1, 2) or len(returns) < 2 or not np.isfinite(returns).all():
        raise ValueError("returns must be finite with shape (T,) or (T, K)")
    if n_resamples < 1 or not 0 < level < 1:
        raise ValueError("n_resamples must be positive and level must lie between 0 and 1")
    rng = np.random.default_rng(seed)
    draws = np.array(
        [
            statistic(
                returns[stationary_bootstrap_rows(len(returns), mean_block=mean_block, rng=rng)]
            )
            for _ in range(n_resamples)
        ]
    )
    if not np.isfinite(draws).all():
        raise ValueError("the statistic was undefined on at least one resample")
    low, high = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return Interval(float(statistic(returns)), float(low), float(high))


def probabilistic_sharpe(
    observed: float,
    n_steps: int,
    *,
    benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Confidence that the true Sharpe ratio exceeds ``benchmark``, from one track record.

    ``kurtosis`` is the plain fourth standardised moment, 3 for a normal distribution. Negative
    skew and fat tails both lower the answer for a positive Sharpe ratio. The formula treats
    returns as independent over time.
    """
    if n_steps < 2:
        raise ValueError("n_steps must be at least 2")
    variance = 1 - skew * observed + (kurtosis - 1) / 4 * observed**2
    if not variance > 0:
        raise ValueError("no return distribution has this skew and kurtosis")
    return _NORMAL.cdf((observed - benchmark) * math.sqrt((n_steps - 1) / variance))


def expected_max_sharpe(n_trials: int, trial_variance: float) -> float:
    """Best Sharpe ratio to expect from ``n_trials`` independent strategies with no skill.

    ``trial_variance`` is the variance of the per-step Sharpe ratios across the trials.
    """
    if n_trials < 1 or trial_variance < 0:
        raise ValueError("n_trials must be at least 1 and trial_variance must not be negative")
    if n_trials == 1:
        return 0.0
    first = _NORMAL.inv_cdf(1 - 1 / n_trials)
    second = _NORMAL.inv_cdf(1 - 1 / (n_trials * math.e))
    return math.sqrt(trial_variance) * ((1 - np.euler_gamma) * first + np.euler_gamma * second)


def deflated_sharpe(returns, trial_sharpes) -> float:
    """Confidence that the chosen strategy has skill, given everything that was tried.

    ``returns`` belongs to the chosen strategy. ``trial_sharpes`` holds the per-step Sharpe ratio
    of every configuration that was run, including the bad ones and the chosen one. Leaving
    trials out makes the answer too high. Trials that resemble each other count as fewer
    independent ones, so the answer is then too low.
    """
    returns = _as_returns(returns)
    trials = np.asarray(trial_sharpes, dtype=float)
    if trials.ndim != 1 or not len(trials) or not np.isfinite(trials).all():
        raise ValueError("trial_sharpes must be a list of finite numbers")
    observed = sharpe(returns)
    if math.isnan(observed):
        raise ValueError("returns are constant")
    centred = returns - returns.mean()
    scale = math.sqrt(np.mean(centred**2))
    variance = float(trials.var(ddof=1)) if len(trials) > 1 else 0.0
    return probabilistic_sharpe(
        observed,
        len(returns),
        benchmark=expected_max_sharpe(len(trials), variance),
        skew=float(np.mean((centred / scale) ** 3)),
        kurtosis=float(np.mean((centred / scale) ** 4)),
    )


def _as_returns(returns):
    returns = np.asarray(returns, dtype=float)
    if returns.ndim != 1 or len(returns) < 2 or not np.isfinite(returns).all():
        raise ValueError("returns must be finite with shape (T,) and at least two entries")
    return returns

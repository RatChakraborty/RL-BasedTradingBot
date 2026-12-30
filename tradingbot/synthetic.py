"""Synthetic price paths with a known answer, for testing agents before touching real data.

Every generator returns prices of shape (T, N) whose first row is ``start``. The same seed
gives the same path.

``gbm_prices`` has no predictable timing signal, so an agent that beats buy and hold on it
after costs is either lucky or leaking the future. ``ar1_prices`` has a signal of known size,
so an agent that cannot find it is broken. ``regime_switching_prices`` changes drift and
volatility along a hidden Markov chain. Hamilton (1989), https://doi.org/10.2307/1912559, fits
a model with Markov shifts in the mean growth rate to US output.
"""

from __future__ import annotations

import numpy as np


def gbm_prices(
    n_steps: int,
    *,
    start=100.0,
    mu=0.0,
    sigma=0.2,
    correlation=None,
    dt: float = 1 / 252,
    seed=None,
) -> np.ndarray:
    """Geometric Brownian motion with annual drift ``mu`` and annual volatility ``sigma``.

    ``start``, ``mu`` and ``sigma`` are scalars or have shape (N,). The expected price after t
    years is ``start * exp(mu * t)``. ``correlation`` is an (N, N) matrix, or None for
    independent assets.
    """
    rng = np.random.default_rng(seed)
    _check_steps(n_steps, dt)
    correlation = None if correlation is None else np.asarray(correlation, dtype=float)
    n_assets = _n_assets(start, mu, sigma, size=1 if correlation is None else len(correlation))
    start, mu, sigma = (np.broadcast_to(np.asarray(x, float), n_assets) for x in (start, mu, sigma))
    _check_levels(start, sigma)

    shocks = rng.standard_normal((n_steps - 1, n_assets))
    if correlation is not None:
        shocks = shocks @ _matrix_root(correlation, n_assets).T
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    return _to_prices(start, log_returns)


def ar1_prices(n_steps: int, *, start=100.0, phi=0.3, sigma=0.01, seed=None) -> np.ndarray:
    """Prices whose log returns follow ``r[t] = phi * r[t-1] + noise``.

    ``sigma`` is the per-step standard deviation of the returns themselves, not of the noise.
    Positive ``phi`` gives momentum and negative ``phi`` gives reversal. The best forecast of
    the next log return from the last one is ``phi * r[t]``.
    """
    rng = np.random.default_rng(seed)
    _check_steps(n_steps, 1.0)
    n_assets = _n_assets(start, phi, sigma)
    start, phi, sigma = (
        np.broadcast_to(np.asarray(x, float), n_assets) for x in (start, phi, sigma)
    )
    _check_levels(start, sigma)
    if not (np.abs(phi) < 1).all():
        raise ValueError("phi must lie strictly between -1 and 1")

    noise = rng.standard_normal((n_steps - 1, n_assets)) * sigma
    log_returns = np.empty_like(noise)
    if n_steps > 1:
        log_returns[0] = noise[0]  # Starts in the stationary distribution.
        for t in range(1, n_steps - 1):
            log_returns[t] = phi * log_returns[t - 1] + np.sqrt(1 - phi**2) * noise[t]
    return _to_prices(start, log_returns)


def regime_switching_prices(
    n_steps: int,
    *,
    transition,
    mu,
    sigma,
    start=100.0,
    initial_regime: int = 0,
    dt: float = 1 / 252,
    seed=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Prices whose drift and volatility depend on a hidden regime.

    ``transition[i, j]`` is the chance of moving from regime i to regime j in one step. ``mu``
    and ``sigma`` have shape (K,) or (K, N). Returns ``(prices, regimes)`` where ``regimes``
    has shape (T - 1,) and ``regimes[t]`` drives the return from row t to row t + 1. An agent
    must not see it.
    """
    rng = np.random.default_rng(seed)
    _check_steps(n_steps, dt)
    transition = np.asarray(transition, dtype=float)
    k = len(transition)
    if transition.shape != (k, k) or (transition < 0).any():
        raise ValueError("transition must be a square matrix of probabilities")
    if not np.allclose(transition.sum(axis=1), 1.0):
        raise ValueError("each row of transition must sum to 1")
    if not 0 <= initial_regime < k:
        raise ValueError("initial_regime is not a row of transition")
    mu, sigma = (_by_regime(x, k) for x in (mu, sigma))
    n_assets = _n_assets(start, size=max(mu.shape[1], sigma.shape[1]))
    start = np.broadcast_to(np.asarray(start, float), n_assets)
    mu, sigma = (np.broadcast_to(x, (k, n_assets)) for x in (mu, sigma))
    _check_levels(start, sigma)

    regimes = np.empty(n_steps - 1, dtype=int)
    cumulative = np.cumsum(transition, axis=1)
    cumulative[:, -1] = 1.0
    draws = rng.random(n_steps - 1)
    current = initial_regime
    for t in range(n_steps - 1):
        regimes[t] = current
        current = int(np.searchsorted(cumulative[current], draws[t], side="right"))

    shocks = rng.standard_normal((n_steps - 1, n_assets))
    mu, sigma = mu[regimes], sigma[regimes]
    return _to_prices(start, (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks), regimes


def _to_prices(start, log_returns):
    path = np.vstack([np.zeros(log_returns.shape[1]), np.cumsum(log_returns, axis=0)])
    return start * np.exp(path)


def _by_regime(x, k):
    x = np.asarray(x, dtype=float)
    x = x[:, None] if x.ndim == 1 else x
    if x.ndim != 2 or len(x) != k:
        raise ValueError("mu and sigma need one row per regime")
    return x


def _n_assets(*values, size=1):
    for value in values:
        shape = np.shape(value)
        if len(shape) > 1:
            raise ValueError("per-asset parameters must be scalars or have shape (N,)")
        length = shape[0] if shape else 1
        if length != 1 and size not in (1, length):
            raise ValueError("per-asset parameters disagree about the number of assets")
        size = max(size, length)
    return size


def _check_steps(n_steps, dt):
    if n_steps < 1 or dt <= 0:
        raise ValueError("n_steps must be at least 1 and dt must be positive")


def _check_levels(start, sigma):
    if not (np.asarray(start) > 0).all() or not (np.asarray(sigma) >= 0).all():
        raise ValueError("start must be positive and sigma must not be negative")


def _matrix_root(correlation, n_assets):
    """Return L with L @ L.T equal to the matrix. Works for singular matrices too."""
    if correlation.shape != (n_assets, n_assets) or not np.allclose(correlation, correlation.T):
        raise ValueError("correlation must be a symmetric (N, N) matrix")
    if not np.allclose(np.diag(correlation), 1.0):
        raise ValueError("correlation must have ones on its diagonal")
    values, vectors = np.linalg.eigh(correlation)
    if values.min() < -1e-10:
        raise ValueError("correlation must be positive semidefinite")
    return vectors * np.sqrt(np.clip(values, 0, None))

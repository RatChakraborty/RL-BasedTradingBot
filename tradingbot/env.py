"""A portfolio environment with the Gymnasium interface.

Timing. At step t the agent sees the features of row t and the weights it holds, then picks
target weights at the close of t. Those weights earn the return from t to t+1. The agent never
sees a price or a feature from a later row.

Accounting. Trading from the held weights to the target costs ``|change| * cost_bps / 10000``
of equity per asset, charged before the return is earned. With c the summed cost and g the
weighted return, equity is multiplied by ``(1 - c) * (1 + g)``. Afterwards the held weights
drift with prices, so holding a fixed target still causes trades. Cash earns nothing and short
positions pay no borrowing fee.

Gymnasium is optional. Without it the class has the same ``reset`` and ``step`` but no spaces.
"""

from __future__ import annotations

import numpy as np

try:
    import gymnasium
    from gymnasium.spaces import Box
except ImportError:
    gymnasium = None

    class _Base:
        np_random = None

        def reset(self, *, seed=None, options=None):
            if seed is not None or self.np_random is None:
                self.np_random = np.random.default_rng(seed)

else:
    _Base = gymnasium.Env

LOG_FLOOR = 1e-6  # A wiped-out account gets the log reward of losing all but this fraction.


class TradingEnv(_Base):
    """Trade N assets by choosing their weights.

    prices: shape (T, N).
    features: shape (T, F) or (T, N, F), where row t is known at the close of t. NaN rows are
        allowed at the start only, and episodes begin after them. None means the last one-step
        return of each asset.
    cost_bps: a scalar, shape (N,) or shape (T, N).
    max_gross: the largest allowed sum of absolute weights. Larger actions are scaled down.
    allow_short: if False, negative weights become 0.
    reward: "log" for the log growth of equity or "simple" for its fractional change.
    episode_length: steps per episode, each from a random start. None runs the whole history.

    ``reset(options={"start": t})`` picks the first row. Reaching the end of the data sets
    ``truncated``, since the market does not end there. Losing all equity sets ``terminated``.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        prices,
        features=None,
        *,
        cost_bps=0.0,
        max_gross: float = 1.0,
        allow_short: bool = True,
        reward: str = "log",
        episode_length: int | None = None,
    ):
        prices = np.asarray(prices, dtype=float)
        if prices.ndim != 2 or len(prices) < 2:
            raise ValueError("prices must have shape (T, N) with at least two rows")
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("prices must be finite and positive")
        if reward not in ("log", "simple"):
            raise ValueError("reward must be 'log' or 'simple'")
        if max_gross <= 0:
            raise ValueError("max_gross must be positive")
        self.n_rows, self.n_assets = prices.shape
        self.returns = prices[1:] / prices[:-1] - 1  # Row t is earned from t to t+1.

        if features is None:
            features = np.vstack([np.full(self.n_assets, np.nan), self.returns])
        features = np.asarray(features, dtype=float)
        if features.ndim not in (2, 3) or len(features) != self.n_rows:
            raise ValueError("features must have shape (T, F) or (T, N, F)")
        self.features = features.reshape(self.n_rows, -1)
        bad_rows = np.flatnonzero(~np.isfinite(self.features).all(axis=1))
        self.first_row = int(bad_rows[-1]) + 1 if len(bad_rows) else 0
        if np.isfinite(self.features[: self.first_row]).all(axis=1).any():
            raise ValueError("features may only be missing at the start of the history")

        cost = np.asarray(cost_bps, dtype=float)
        if not np.isfinite(cost).all() or (cost < 0).any():
            raise ValueError("cost_bps must be finite and must not be negative")
        self.cost_rate = np.broadcast_to(cost, prices.shape) / 1e4

        available = self.n_rows - 1 - self.first_row
        if available < 1:
            raise ValueError("no row has both features and a next price")
        if episode_length is not None and not 1 <= episode_length <= available:
            raise ValueError(f"episode_length must be between 1 and {available}")
        self.episode_length = episode_length
        self.max_gross = float(max_gross)
        self.allow_short = allow_short
        self.reward_kind = reward
        self._done = True

        if gymnasium is not None:
            low = -self.max_gross if allow_short else 0.0
            size = self.features.shape[1] + self.n_assets
            self.action_space = Box(low, self.max_gross, (self.n_assets,), np.float32)
            self.observation_space = Box(-np.inf, np.inf, (size,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        last_start = self.n_rows - 1 - (self.episode_length or 1)
        if options and "start" in options:
            start = int(options["start"])
            if not self.first_row <= start <= last_start:
                raise ValueError(f"start must be between {self.first_row} and {last_start}")
        elif self.episode_length is None:
            start = self.first_row
        else:
            start = int(self.np_random.integers(self.first_row, last_start + 1))
        self.t = start
        self.end = self.n_rows - 1 if self.episode_length is None else start + self.episode_length
        self.equity = 1.0
        self.held = np.zeros(self.n_assets)
        self._done = False
        return self._observation(), {"row": self.t, "equity": self.equity}

    def step(self, action):
        if self._done:
            raise RuntimeError("call reset before step")
        target = self.project(action)
        traded = np.abs(target - self.held)
        cost = float(traded @ self.cost_rate[self.t])
        returns = self.returns[self.t]
        growth = 1 + float(target @ returns)
        factor = (1 - cost) * growth
        ruined = cost >= 1 or growth <= 0
        if ruined:
            factor = 0.0
            self.held = np.zeros(self.n_assets)
        else:
            self.held = target * (1 + returns) / growth
        self.equity *= factor
        self.t += 1
        truncated = not ruined and self.t >= self.end
        self._done = ruined or truncated
        reward = factor - 1 if self.reward_kind == "simple" else np.log(max(factor, LOG_FLOOR))
        info = {
            "row": self.t,
            "equity": self.equity,
            "weights": target,
            "turnover": float(traded.sum()),
            "cost": cost,
        }
        return self._observation(), float(reward), ruined, truncated, info

    def project(self, action) -> np.ndarray:
        """Turn an action into the weights the environment will trade to."""
        target = np.array(action, dtype=float).reshape(-1)
        if target.shape != (self.n_assets,) or not np.isfinite(target).all():
            raise ValueError(f"the action must be {self.n_assets} finite weights")
        if not self.allow_short:
            target = np.maximum(target, 0.0)
        gross = np.abs(target).sum()
        return target * (self.max_gross / gross) if gross > self.max_gross else target

    def _observation(self):
        return np.concatenate([self.features[self.t], self.held]).astype(np.float32)

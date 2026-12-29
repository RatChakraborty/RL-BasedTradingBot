"""Tabular Q-learning, a small agent whose every value can be printed and checked.

The update is the one in Watkins and Dayan (1992), https://doi.org/10.1007/BF00992698. They
prove convergence when the state is Markov, every action keeps being tried in every state and
the step sizes shrink at the right rate. Market data does not meet the first condition, so use
this as a baseline and a debugging tool.

``train`` works with any environment that has the Gymnasium ``reset`` and ``step`` methods.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


class QuantileDiscretizer:
    """Turn F continuous features into one state number by binning each at its quantiles.

    Fit it on training rows only. Fitting on the full history would put the test period into
    the bin edges.
    """

    def __init__(self, n_bins: int = 3):
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        self.n_bins = n_bins
        self.edges = None

    def fit(self, features) -> QuantileDiscretizer:
        """Learn the bin edges from features of shape (T, F). NaN rows are ignored."""
        features = np.asarray(features, dtype=float)
        if features.ndim != 2:
            raise ValueError("features must have shape (T, F)")
        features = features[np.isfinite(features).all(axis=1)]
        if not len(features):
            raise ValueError("features has no complete row")
        self.edges = np.quantile(features, np.arange(1, self.n_bins) / self.n_bins, axis=0).T
        return self

    @property
    def n_states(self) -> int:
        self._check_fitted()
        return self.n_bins ** len(self.edges)

    def __call__(self, row) -> int:
        """State of one feature row of shape (F,), from 0 to ``n_states - 1``."""
        self._check_fitted()
        row = np.asarray(row, dtype=float)
        if row.shape != (len(self.edges),) or not np.isfinite(row).all():
            raise ValueError(f"expected {len(self.edges)} finite features")
        state = 0
        for value, edges in zip(row, self.edges, strict=True):
            state = state * self.n_bins + int(np.searchsorted(edges, value, side="right"))
        return state

    def _check_fitted(self):
        if self.edges is None:
            raise RuntimeError("call fit first")


class QLearningAgent:
    """Epsilon-greedy Q-learning over ``n_states`` by ``n_actions``.

    The step size for a pair visited n times, counting this visit, is
    ``learning_rate / n ** decay``. With ``decay=0`` it is constant. Values between 0.5
    (excluded) and 1 satisfy the convergence conditions.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        *,
        learning_rate: float = 0.1,
        decay: float = 0.0,
        discount: float = 0.99,
        epsilon: float = 0.1,
        seed=None,
    ):
        if n_states < 1 or n_actions < 1:
            raise ValueError("n_states and n_actions must be at least 1")
        if not 0 < learning_rate <= 1 or not 0 <= decay <= 1:
            raise ValueError("learning_rate must lie in (0, 1] and decay in [0, 1]")
        if not 0 <= discount <= 1 or not 0 <= epsilon <= 1:
            raise ValueError("discount and epsilon must lie in [0, 1]")
        self.q = np.zeros((n_states, n_actions))
        self.visits = np.zeros((n_states, n_actions), dtype=int)
        self.learning_rate = learning_rate
        self.decay = decay
        self.discount = discount
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def act(self, state: int, *, greedy: bool = False) -> int:
        """Pick an action. Exploration breaks ties at random, greedy play takes the first."""
        values = self.q[state]
        if greedy:
            return int(np.argmax(values))
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(values)))
        return int(self.rng.choice(np.flatnonzero(values == values.max())))

    def update(self, state: int, action: int, reward: float, next_state: int, terminated: bool):
        """Move one value towards its target and return the error before the move.

        Pass ``terminated``, not ``truncated``. An episode that only ran out of data still has a
        future, so its last step must count the value of the next state.
        """
        future = 0.0 if terminated else self.discount * self.q[next_state].max()
        error = reward + future - self.q[state, action]
        self.visits[state, action] += 1
        step_size = self.learning_rate / self.visits[state, action] ** self.decay
        self.q[state, action] += step_size * error
        return float(error)


def train(
    env,
    agent: QLearningAgent,
    *,
    state_of: Callable[[np.ndarray], int],
    actions,
    episodes: int,
    seed: int | None = None,
) -> np.ndarray:
    """Run ``episodes`` episodes and return the total reward of each, shape (episodes,).

    ``state_of`` maps an observation to a state number. ``actions[i]`` is what the environment
    receives when the agent picks action i. ``seed`` seeds the first reset only, so later
    episodes differ from it. The returned rewards include exploration and are training numbers.
    """
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    if len(actions) != agent.q.shape[1]:
        raise ValueError(f"the agent has {agent.q.shape[1]} actions but {len(actions)} were given")
    totals = np.zeros(episodes)
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        state, done = state_of(obs), False
        while not done:
            action = agent.act(state)
            obs, reward, terminated, truncated, _ = env.step(actions[action])
            next_state = state_of(obs)
            agent.update(state, action, reward, next_state, terminated)
            state, done = next_state, terminated or truncated
            totals[episode] += reward
    return totals


def greedy_policy(agent: QLearningAgent, *, state_of, actions) -> Callable:
    """Freeze the agent into a function from observation to environment action."""
    table = np.argmax(agent.q, axis=1)
    return lambda obs: actions[table[state_of(obs)]]

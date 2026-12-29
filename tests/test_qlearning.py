import numpy as np
import pytest

from tradingbot.qlearning import QLearningAgent, QuantileDiscretizer, greedy_policy, train


class Chain:
    """Three states in a row. Moving right from the last one pays 1 and ends the episode.

    With ``limit`` the episode is cut off after that many steps instead.
    """

    def __init__(self, limit=None):
        self.limit = limit

    def reset(self, *, seed=None, options=None):
        self.s, self.steps = 0, 0
        return np.array([self.s]), {}

    def step(self, move):
        self.steps += 1
        if self.s == 2 and move == 1:
            return np.array([2]), 1.0, True, False, {}
        self.s = min(max(self.s + move, 0), 2)
        return np.array([self.s]), 0.0, False, self.steps == self.limit, {}


def state_of(obs):
    return int(obs[0])


def test_update_by_hand():
    agent = QLearningAgent(2, 2, learning_rate=0.5, discount=0.9)
    agent.q[1] = [2.0, 4.0]
    assert agent.update(0, 1, 1.0, 1, terminated=False) == pytest.approx(4.6)
    assert agent.q[0, 1] == pytest.approx(2.3)
    assert agent.update(0, 0, 1.0, 1, terminated=True) == pytest.approx(1.0)
    assert agent.q[0, 0] == pytest.approx(0.5)


def test_step_size_decay_gives_a_running_mean():
    agent = QLearningAgent(1, 1, learning_rate=1.0, decay=1.0)
    for reward in (1.0, 2.0, 6.0):
        agent.update(0, 0, reward, 0, terminated=True)
    assert agent.q[0, 0] == pytest.approx(3.0)


def test_learns_the_optimal_values_of_a_known_problem():
    agent = QLearningAgent(3, 2, learning_rate=0.5, discount=0.9, epsilon=0.3, seed=0)
    actions = [-1, 1]
    train(Chain(), agent, state_of=state_of, actions=actions, episodes=1500)
    # Moving right is worth 0.9 ** (2 - s). Moving left costs one step to undo, or in state 0
    # just wastes a step.
    expected = [[0.9**3, 0.9**2], [0.9**3, 0.9], [0.9**2, 1.0]]
    np.testing.assert_allclose(agent.q, expected, atol=1e-3)
    policy = greedy_policy(agent, state_of=state_of, actions=actions)
    assert [policy(np.array([s])) for s in range(3)] == [1, 1, 1]


def test_truncation_still_counts_the_future():
    agent = QLearningAgent(3, 1, learning_rate=1.0, discount=0.9)
    agent.q[1, 0] = 10.0
    train(Chain(limit=1), agent, state_of=state_of, actions=[1], episodes=1)
    assert agent.q[0, 0] == pytest.approx(9.0)


def test_train_returns_reward_per_episode_and_repeats_with_a_seed():
    def run():
        agent = QLearningAgent(3, 2, epsilon=0.5, seed=4)
        env = Chain(limit=6)
        return train(env, agent, state_of=state_of, actions=[-1, 1], episodes=30), agent.q

    totals, q = run()
    assert totals.shape == (30,) and set(totals) == {0.0, 1.0}
    np.testing.assert_array_equal(q, run()[1])


def test_exploration_rate_and_random_ties():
    agent = QLearningAgent(1, 4, epsilon=0.2, seed=0)
    ties = np.bincount([agent.act(0) for _ in range(4000)], minlength=4)
    assert ties.min() > 850
    agent.q[0, 2] = 1
    share = np.mean([agent.act(0) == 2 for _ in range(4000)])
    assert share == pytest.approx(0.8 + 0.2 / 4, abs=0.02)
    assert all(agent.act(0, greedy=True) == 2 for _ in range(50))


def test_discretizer_by_hand():
    features = np.column_stack([np.arange(9.0), -np.arange(9.0)])
    bins = QuantileDiscretizer(3).fit(np.vstack([[np.nan, 0], features]))
    assert bins.n_states == 9
    # Edges are 8/3 and 16/3 for the first feature and their negatives for the second.
    assert bins([0, -8]) == 0
    assert bins([4, -4]) == 3 * 1 + 1
    assert bins([100, 100]) == 8  # Values outside the fitted range use the outer bins.
    assert sorted({bins([a, c]) for a in (0, 4, 8) for c in (0, -4, -8)}) == list(range(9))


def test_a_value_on_an_edge_goes_to_the_upper_bin():
    bins = QuantileDiscretizer(2).fit([[0.0], [1.0], [2.0]])
    assert [bins([x]) for x in (0.9, 1.0, 1.1)] == [0, 1, 1]


def test_discretizer_bins_hold_equal_shares():
    x = np.random.default_rng(0).normal(size=(3000, 1))
    bins = QuantileDiscretizer(5).fit(x)
    counts = np.bincount([bins(row) for row in x])
    assert counts.tolist() == [600] * 5


def test_errors():
    with pytest.raises(RuntimeError):
        QuantileDiscretizer()([1.0])
    bins = QuantileDiscretizer().fit(np.arange(5.0)[:, None])
    for bad in ([np.nan], [1.0, 2.0]):
        with pytest.raises(ValueError):
            bins(bad)
    with pytest.raises(ValueError):
        QuantileDiscretizer().fit(np.full((3, 1), np.nan))
    for kwargs in ({"learning_rate": 0}, {"decay": 2}, {"discount": 1.1}, {"epsilon": -1}):
        with pytest.raises(ValueError):
            QLearningAgent(2, 2, **kwargs)
    with pytest.raises(ValueError, match="2 actions but 1"):
        train(Chain(), QLearningAgent(3, 2), state_of=state_of, actions=[1], episodes=1)

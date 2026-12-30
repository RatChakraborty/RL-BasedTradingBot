import importlib.util
import sys

import numpy as np
import pytest

import tradingbot.env as env_module
from tradingbot.env import TradingEnv


def random_prices(rows=60, assets=2, seed=0):
    steps = np.random.default_rng(seed).normal(0, 0.02, size=(rows, assets))
    return 100 * np.exp(np.cumsum(steps, axis=0))


def test_two_steps_by_hand():
    prices = np.array([[100.0, 100.0], [110.0, 100.0], [110.0, 90.0]])
    env = TradingEnv(prices, np.zeros((3, 1)), cost_bps=100, reward="simple")
    env.reset()

    # Buying 0.5 + 0.5 costs 1% of equity, then half the book gains 10%.
    obs, reward, terminated, truncated, info = env.step([0.5, 0.5])
    assert info["cost"] == pytest.approx(0.01)
    assert info["equity"] == pytest.approx(0.99 * 1.05)
    assert reward == pytest.approx(0.99 * 1.05 - 1)
    assert not terminated and not truncated
    np.testing.assert_allclose(obs[1:], [0.55 / 1.05, 0.50 / 1.05], rtol=1e-6)

    # The weights drifted by 0.025 / 1.05 each, so going back to half and half trades both.
    _, reward, terminated, truncated, info = env.step([0.5, 0.5])
    turnover = 2 * 0.025 / 1.05
    assert info["turnover"] == pytest.approx(turnover)
    assert reward == pytest.approx((1 - turnover * 0.01) * 0.95 - 1)
    assert truncated and not terminated


def test_the_action_earns_the_next_return_not_the_last_one():
    prices = np.array([[1.0], [2.0], [2.0], [1.0]])
    env = TradingEnv(prices, np.zeros((4, 1)), reward="simple")
    env.reset()
    rewards = [env.step([w])[1] for w in (0, 1, 1)]
    assert rewards == pytest.approx([0, 0, -0.5])


def test_observation_does_not_depend_on_later_prices():
    prices = random_prices()
    changed = prices.copy()
    changed[31:] *= 3
    a, b = TradingEnv(prices), TradingEnv(changed)
    obs_a, _ = a.reset()
    obs_b, _ = b.reset()
    while a.t < 30:
        np.testing.assert_array_equal(obs_a, obs_b)
        obs_a, *_ = a.step([0.3, -0.2])
        obs_b, *_ = b.step([0.3, -0.2])
    np.testing.assert_array_equal(obs_a, obs_b)
    assert a.step([0.3, -0.2])[1] != b.step([0.3, -0.2])[1]


def test_equity_matches_a_ledger_of_shares_and_cash():
    prices = random_prices(assets=3, seed=1)
    env = TradingEnv(prices, np.zeros((60, 1)), cost_bps=[5, 10, 20])
    env.reset()
    rng = np.random.default_rng(2)
    cash, shares = 1.0, np.zeros(3)
    rewards = []
    for t in range(59):
        action = rng.uniform(-1, 1, 3)
        _, reward, _, _, info = env.step(action)
        rewards.append(reward)
        equity = cash + shares @ prices[t]
        held = shares * prices[t] / equity
        fee = equity * np.abs(info["weights"] - held) @ (np.array([5, 10, 20]) / 1e4)
        equity -= fee
        shares = info["weights"] * equity / prices[t]
        cash = equity - shares @ prices[t]
        assert info["equity"] == pytest.approx(cash + shares @ prices[t + 1])
    assert np.exp(sum(rewards)) == pytest.approx(env.equity)


def test_actions_are_projected():
    env = TradingEnv(random_prices(), max_gross=1.0)
    np.testing.assert_allclose(env.project([3, -1]), [0.75, -0.25])
    np.testing.assert_allclose(env.project([0.2, -0.1]), [0.2, -0.1])
    long_only = TradingEnv(random_prices(), allow_short=False)
    np.testing.assert_allclose(long_only.project([0.5, -4]), [0.5, 0])
    for bad in ([np.nan, 0], [1.0], [1, 2, 3]):
        with pytest.raises(ValueError):
            env.project(bad)


def test_losing_everything_terminates():
    env = TradingEnv([[1.0], [2.5], [3.0]], np.zeros((3, 1)))
    env.reset()
    _, reward, terminated, truncated, info = env.step([-1])
    assert terminated and not truncated
    assert info["equity"] == 0 and reward == pytest.approx(np.log(1e-6))
    with pytest.raises(RuntimeError):
        env.step([0])


def test_ruin_on_the_last_row_is_not_a_truncation():
    env = TradingEnv([[1.0], [2.5]], np.zeros((2, 1)))
    env.reset()
    _, _, terminated, truncated, _ = env.step([-1])
    assert (terminated, truncated) == (True, False)


def test_warm_up_rows_are_skipped_and_gaps_rejected():
    features = np.zeros((60, 2, 3))
    features[:7, 1, 2] = np.nan
    env = TradingEnv(random_prices(), features)
    assert env.reset()[1]["row"] == 7
    features[20] = np.nan
    with pytest.raises(ValueError, match="start of the history"):
        TradingEnv(random_prices(), features)


def test_random_starts_cover_the_range_and_repeat_with_a_seed():
    env = TradingEnv(random_prices(rows=12), episode_length=5)
    first = env.reset(seed=3)[1]["row"]
    starts = {env.reset()[1]["row"] for _ in range(200)}
    assert starts == set(range(1, 7))
    assert env.reset(seed=3)[1]["row"] == first
    assert env.reset(options={"start": 6})[1]["row"] == 6
    steps = 0
    done = False
    while not done:
        _, _, _, done, _ = env.step([0, 0])
        steps += 1
    assert steps == 5
    with pytest.raises(ValueError):
        env.reset(options={"start": 7})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cost_bps": -1},
        {"reward": "sharpe"},
        {"max_gross": 0},
        {"episode_length": 59},
        {"features": np.zeros((5, 1))},
    ],
)
def test_bad_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        TradingEnv(random_prices(), **kwargs)


def test_gymnasium_checker():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env

    check_env(TradingEnv(random_prices(), cost_bps=5, episode_length=10), skip_render_check=True)


def test_works_without_gymnasium(monkeypatch):
    monkeypatch.setitem(sys.modules, "gymnasium", None)
    spec = importlib.util.spec_from_file_location("env_without_gym", env_module.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.gymnasium is None
    env = module.TradingEnv(random_prices(), episode_length=10)
    first = env.reset(seed=3)[1]["row"]
    assert env.reset(seed=3)[1]["row"] == first
    assert env.step([0.5, 0.5])[4]["equity"] > 0

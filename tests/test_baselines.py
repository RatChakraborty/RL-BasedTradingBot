import numpy as np
import pytest

from tradingbot import baselines as b

STRATEGIES = {
    "hold": b.buy_and_hold,
    "equal": b.equal_weight,
    "inverse_vol": lambda p: b.inverse_volatility(p, 10),
    "momentum": lambda p: b.time_series_momentum(p, 10),
    "crossover": lambda p: b.moving_average_crossover(p, 3, 10),
}


@pytest.fixture
def prices():
    steps = np.random.default_rng(0).normal(0, [0.01, 0.02, 0.04], size=(90, 3))
    return 100 * np.exp(np.cumsum(steps, axis=0))


@pytest.mark.parametrize("name", STRATEGIES)
def test_weights_use_only_the_past_and_no_leverage(name, prices):
    strategy = STRATEGIES[name]
    full = strategy(prices)
    assert full.shape == prices.shape
    assert (np.abs(full).sum(axis=1) <= 1 + 1e-12).all()
    for end in range(1, len(prices)):
        np.testing.assert_allclose(strategy(prices[:end]), full[:end], atol=1e-12)


def test_buy_and_hold_by_hand():
    prices = np.array([[10.0, 10.0], [30.0, 10.0]])
    np.testing.assert_allclose(b.buy_and_hold(prices), [[0.5, 0.5], [0.75, 0.25]])
    # Half in cash. The first asset grows from 0.5 to 1.5 of a book now worth 2.
    np.testing.assert_allclose(b.buy_and_hold(prices, [0.5, 0])[1], [0.75, 0])


def test_buy_and_hold_never_trades(prices):
    w = b.buy_and_hold(prices, [0.2, 0.3, 0.4])
    r = prices[1:] / prices[:-1] - 1
    growth = 1 + (w[:-1] * r).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(w[:-1] * (1 + r) / growth, w[1:])
    assert growth.prod() == pytest.approx(0.1 + [0.2, 0.3, 0.4] @ (prices[-1] / prices[0]))


def test_inverse_volatility_by_hand():
    # Log returns are +-0.01 and +-0.03, so the volatilities are in a ratio of 1 to 3.
    prices = np.exp(np.array([[0, 0], [0.01, 0.03], [0, 0]]))
    np.testing.assert_allclose(b.inverse_volatility(prices, 2), [[0, 0], [0, 0], [0.75, 0.25]])


def test_inverse_volatility_holds_cash_when_an_asset_is_frozen():
    prices = np.column_stack([np.full(5, 7.0), [1, 2, 1, 2, 1]])
    assert not b.inverse_volatility(prices, 2).any()


def test_momentum_by_hand():
    prices = np.array([[1.0, 4.0], [2.0, 4.0], [3.0, 2.0], [1.0, 4.0]])
    expected = [[0, 0], [0, 0], [0.5, -0.5], [-0.5, 0]]
    np.testing.assert_allclose(b.time_series_momentum(prices, 2), expected)
    long_only = b.time_series_momentum(prices, 2, allow_short=False)
    np.testing.assert_allclose(long_only, np.maximum(expected, 0))


def test_crossover_by_hand():
    prices = np.array([[1.0], [2.0], [3.0], [1.0], [1.0], [1.0]])
    # Fast average (last price) against slow average (last three prices).
    # 3 > 2, 1 < 2, 1 < 5/3, 1 = 1.
    expected = [0, 0, 1, -1, -1, 0]
    assert b.moving_average_crossover(prices, 1, 3)[:, 0].tolist() == expected


def test_flat_prices_give_no_signal():
    prices = np.full((40, 2), 0.1)
    assert not b.time_series_momentum(prices, 5).any()
    assert not b.moving_average_crossover(prices, 3, 7).any()


def test_random_weights_are_seeded_and_held(prices):
    w = b.random_weights(prices, seed=1, hold=7)
    np.testing.assert_array_equal(w, b.random_weights(prices, seed=1, hold=7))
    assert w.shape == prices.shape
    assert set(np.round(np.unique(w * 3)).astype(int)) == {-1, 0, 1}
    changed = np.flatnonzero((np.diff(w, axis=0) != 0).any(axis=1)) + 1
    assert len(changed) and (changed % 7 == 0).all()


def test_short_history_holds_cash():
    prices = np.array([[1.0], [2.0]])
    assert not b.inverse_volatility(prices, 5).any()
    assert not b.time_series_momentum(prices, 5).any()
    assert not b.moving_average_crossover(prices, 2, 5).any()


def test_bad_arguments_raise(prices):
    for call in (
        lambda: b.equal_weight(prices[:, 0]),
        lambda: b.equal_weight(-prices),
        lambda: b.buy_and_hold(prices, [0.5, 0.5]),
        lambda: b.buy_and_hold(prices, [0.8, 0.8, 0]),
        lambda: b.moving_average_crossover(prices, 5, 5),
        lambda: b.time_series_momentum(prices, 0),
    ):
        with pytest.raises(ValueError):
            call()

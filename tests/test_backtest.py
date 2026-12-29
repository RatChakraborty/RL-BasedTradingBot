import numpy as np
import pytest

from tradingbot.backtest import run_backtest


@pytest.fixture
def market():
    rng = np.random.default_rng(0)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, size=(80, 3)), axis=0))
    weights = rng.uniform(-0.6, 0.6, size=(80, 3))
    return prices, weights


def ledger(prices, weights, cost_bps):
    """The same accounting done one row at a time with share counts and cash."""
    cash, shares, equity = 1.0, np.zeros(prices.shape[1]), [1.0]
    for t in range(len(prices) - 1):
        value = cash + shares @ prices[t]
        fee = np.abs(weights[t] * value - shares * prices[t]) @ cost_bps[t] / 1e4
        value -= fee
        shares = weights[t] * value / prices[t]
        cash = value - shares @ prices[t]
        equity.append(cash + shares @ prices[t + 1])
    return np.array(equity)


def test_two_steps_by_hand():
    prices = [[100, 100], [110, 100], [110, 90]]
    result = run_backtest(prices, np.full((3, 2), 0.5), cost_bps=100)
    drift_trade = 2 * 0.025 / 1.05
    np.testing.assert_allclose(result.gross_returns, [0.05, -0.05])
    np.testing.assert_allclose(result.turnover, [1.0, drift_trade])
    np.testing.assert_allclose(result.costs, [0.01, drift_trade * 0.01])
    np.testing.assert_allclose(
        result.equity, [1, 0.99 * 1.05, 0.99 * 1.05 * (1 - drift_trade * 0.01) * 0.95]
    )


def test_weights_earn_the_next_return_only():
    prices = np.array([[1.0], [2.0], [2.0], [1.0]])
    for row, expected in enumerate([1.0, 0.0, -0.5]):
        weights = np.zeros((4, 1))
        weights[row] = 1
        result = run_backtest(prices, weights)
        assert result.returns[row] == pytest.approx(expected)
        assert np.delete(result.returns, row).tolist() == [0, 0]
    # A position taken at the last close has no return to earn.
    weights = np.zeros((4, 1))
    weights[3] = 1
    assert run_backtest(prices, weights).equity.tolist() == [1, 1, 1, 1]


def test_later_prices_and_weights_do_not_change_earlier_results(market):
    prices, weights = market
    base = run_backtest(prices, weights, cost_bps=10)
    prices2, weights2 = prices.copy(), weights.copy()
    prices2[41:] *= 1.7
    weights2[41:] *= -1
    changed = run_backtest(prices2, weights2, cost_bps=10)
    np.testing.assert_array_equal(base.equity[:41], changed.equity[:41])
    assert base.equity[41] != changed.equity[41]


@pytest.mark.parametrize("cost", [0.0, 25.0, np.array([1.0, 10.0, 50.0]), "table"])
def test_matches_the_share_ledger(market, cost):
    prices, weights = market
    if isinstance(cost, str):
        cost = np.random.default_rng(1).uniform(0, 80, size=prices.shape)
    table = np.broadcast_to(np.asarray(cost, dtype=float), prices.shape)
    result = run_backtest(prices, weights, cost_bps=cost)
    np.testing.assert_allclose(result.equity, ledger(prices, weights, table), rtol=1e-10)
    np.testing.assert_allclose(np.cumprod(1 + result.returns), result.equity[1:])


def test_fully_invested_single_asset_trades_once():
    prices = np.array([[10.0], [12.0], [9.0], [15.0]])
    result = run_backtest(prices, np.ones((4, 1)), cost_bps=20)
    np.testing.assert_allclose(result.turnover, [1, 0, 0], atol=1e-12)
    assert result.equity[-1] == pytest.approx(0.998 * 1.5)


def test_flipping_a_position_pays_for_both_sides():
    result = run_backtest(np.ones((3, 1)), [[1.0], [-1.0], [0.0]], cost_bps=10)
    np.testing.assert_allclose(result.costs, [0.001, 0.002])
    assert result.trades[:, 0].tolist() == [1, -2]


def test_ruin_stops_the_book():
    prices = np.array([[1.0], [1.1], [2.5], [2.0], [1.0]])
    result = run_backtest(prices, -np.ones((5, 1)), cost_bps=10)
    assert result.ruined_at == 1
    assert result.equity[2:].tolist() == [0, 0, 0]
    assert result.returns[1:].tolist() == [-1, 0, 0]
    assert result.turnover[2:].tolist() == [0, 0]


def test_result_does_not_alias_or_change_inputs(market):
    prices, weights = market
    before = prices.copy(), weights.copy()
    run_backtest(prices, weights, cost_bps=5)
    np.testing.assert_array_equal(prices, before[0])
    np.testing.assert_array_equal(weights, before[1])


def test_bad_inputs_raise(market):
    prices, weights = market
    hole = weights.copy()
    hole[3, 1] = np.nan
    for args, kwargs in [
        ((prices, weights[:-1]), {}),
        ((prices, hole), {}),
        ((-prices, weights), {}),
        ((prices[:1], weights[:1]), {}),
        ((prices, weights), {"cost_bps": -1}),
    ]:
        with pytest.raises(ValueError):
            run_backtest(*args, **kwargs)

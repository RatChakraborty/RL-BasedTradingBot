import numpy as np
import pytest

from tradingbot.costs import CostModel, half_spread_bps, trailing_dollar_volume


def test_half_spread_by_hand():
    # Mid 100 and half spread 0.05, which is 5 bps.
    assert half_spread_bps(99.95, 100.05) == pytest.approx(5)
    with pytest.raises(ValueError):
        half_spread_bps([100.0], [99.0])


def test_flat_costs_charge_buys_and_sells_alike():
    model = CostModel(commission_bps=1, half_spread_bps=4)
    trades = np.array([[0.5, -0.5], [0.0, -0.2]])
    np.testing.assert_allclose(model.cost_bps(trades), 5)
    np.testing.assert_allclose(model.cost_fraction(trades), [5e-4, 1e-4])


def test_square_root_impact_by_hand():
    # Trading 10,000 of 1,000,000 is 1% participation, so 2% volatility * 0.1 = 20 bps.
    model = CostModel(half_spread_bps=3, impact_coefficient=1.0)
    market = {"equity": 20_000, "dollar_volume": [[1e6]], "volatility": [[0.02]]}
    assert model.cost_bps([[0.5]], **market)[0, 0] == pytest.approx(23)
    assert model.cost_fraction([[-0.5]], **market)[0] == pytest.approx(0.5 * 23e-4)


def test_cost_grows_with_size_as_a_power():
    for exponent in (0.5, 0.6, 1.0):
        model = CostModel(impact_coefficient=0.7, impact_exponent=exponent)
        market = {"dollar_volume": [[1e6]], "volatility": [[0.02]]}
        small = model.cost_fraction([[0.1]], equity=1e4, **market)[0]
        large = model.cost_fraction([[0.1]], equity=4e4, **market)[0]
        assert large / small == pytest.approx(4**exponent)


def test_equity_can_change_over_time():
    model = CostModel(impact_coefficient=1.0)
    rate = model.cost_bps(
        np.ones((2, 1)), equity=[1e4, 4e4], dollar_volume=[[1e6]], volatility=[[0.01]]
    )
    np.testing.assert_allclose(rate[:, 0], [10, 20])


def test_missing_market_data_only_matters_where_something_trades():
    model = CostModel(commission_bps=1, impact_coefficient=1.0)
    volume = np.array([[np.nan], [0.0], [1e6]])
    volatility = np.full((3, 1), 0.01)
    market = {"equity": 1e4, "dollar_volume": volume, "volatility": volatility}
    np.testing.assert_allclose(model.cost_bps([[0], [0], [1.0]], **market)[:, 0], [1, 1, 11])
    for row in (0, 1):
        trades = np.zeros((3, 1))
        trades[row] = 0.1
        with pytest.raises(ValueError, match=f"row {row}, asset 0"):
            model.cost_bps(trades, **market)
    with pytest.raises(ValueError, match="impact needs"):
        model.cost_bps([[1.0]])


def test_trailing_volume_uses_only_the_past():
    close = np.full((4, 1), 10.0)
    volume = np.array([[1.0], [3.0], [5.0], [1000.0]])
    out = trailing_dollar_volume(close, volume, window=2)[:, 0]
    np.testing.assert_allclose(out, [np.nan, 20, 40, 5025])
    np.testing.assert_allclose(trailing_dollar_volume(close[:3], volume[:3], 2)[:, 0], out[:3])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"commission_bps": -1},
        {"half_spread_bps": np.nan},
        {"impact_exponent": 0},
        {"impact_exponent": 1.5},
    ],
)
def test_bad_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        CostModel(**kwargs)

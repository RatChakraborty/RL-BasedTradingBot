import numpy as np
import pytest

from tradingbot.synthetic import ar1_prices, gbm_prices, regime_switching_prices


def log_returns(prices):
    return np.diff(np.log(prices), axis=0)


def test_shape_start_and_seed():
    prices = gbm_prices(50, start=[10, 20], seed=1)
    assert prices.shape == (50, 2)
    assert prices[0].tolist() == [10, 20]
    assert (prices > 0).all()
    np.testing.assert_array_equal(prices, gbm_prices(50, start=[10, 20], seed=1))
    assert not np.allclose(prices, gbm_prices(50, start=[10, 20], seed=2))


def test_gbm_without_noise_follows_the_drift():
    prices = gbm_prices(3, start=100, mu=0.1, sigma=0, dt=1.0)
    np.testing.assert_allclose(prices[:, 0], [100, 100 * np.exp(0.1), 100 * np.exp(0.2)])


def test_gbm_mean_and_volatility():
    # 40,000 assets over one step of a full year, so sample errors are small and known.
    n = 40_000
    prices = gbm_prices(2, start=np.ones(n), mu=0.1, sigma=0.2, dt=1.0, seed=3)
    r = log_returns(prices)[0]
    assert r.std() == pytest.approx(0.2, rel=0.02)
    assert r.mean() == pytest.approx(0.1 - 0.5 * 0.2**2, abs=5 * 0.2 / np.sqrt(n))
    assert prices[1].mean() == pytest.approx(np.exp(0.1), rel=0.006)


def test_gbm_correlation():
    corr = [[1, 0.8], [0.8, 1]]
    r = log_returns(gbm_prices(20_000, correlation=corr, seed=4))
    assert np.corrcoef(r.T)[0, 1] == pytest.approx(0.8, abs=0.02)


def test_gbm_accepts_perfect_correlation():
    r = log_returns(gbm_prices(100, correlation=np.ones((2, 2)), seed=4))
    np.testing.assert_allclose(r[:, 0], r[:, 1], atol=1e-9)


def test_gbm_has_no_serial_correlation_and_ar1_does():
    flat = log_returns(gbm_prices(20_000, seed=5))[:, 0]
    trend = log_returns(ar1_prices(20_000, phi=0.3, sigma=0.01, seed=5))[:, 0]
    assert np.corrcoef(flat[1:], flat[:-1])[0, 1] == pytest.approx(0, abs=0.03)
    assert np.corrcoef(trend[1:], trend[:-1])[0, 1] == pytest.approx(0.3, abs=0.03)
    assert trend.std() == pytest.approx(0.01, rel=0.03)


def test_ar1_volatility_is_the_same_at_every_step():
    r = log_returns(ar1_prices(4, start=np.ones(40_000), phi=0.8, sigma=0.01, seed=6))
    np.testing.assert_allclose(r.std(axis=1), 0.01, rtol=0.02)


def test_regimes_drive_the_next_return():
    prices, regimes = regime_switching_prices(
        5, transition=[[0, 1], [1, 0]], mu=[1.0, -2.0], sigma=[0, 0], dt=0.1
    )
    assert regimes.tolist() == [0, 1, 0, 1]
    np.testing.assert_allclose(log_returns(prices)[:, 0], [0.1, -0.2, 0.1, -0.2])


def test_regime_occupancy_and_volatility():
    prices, regimes = regime_switching_prices(
        60_000, transition=[[0.98, 0.02], [0.06, 0.94]], mu=[0, 0], sigma=[0.1, 0.4], seed=7
    )
    # The stationary share of regime 1 is 0.02 / (0.02 + 0.06).
    assert regimes.mean() == pytest.approx(0.25, abs=0.03)
    assert (regimes[1:][regimes[:-1] == 0] == 1).mean() == pytest.approx(0.02, abs=0.003)
    r = log_returns(prices)[:, 0] * np.sqrt(252)
    assert r[regimes == 0].std() == pytest.approx(0.1, rel=0.03)
    assert r[regimes == 1].std() == pytest.approx(0.4, rel=0.03)


def test_regime_parameters_per_asset():
    prices, _ = regime_switching_prices(
        3, transition=[[1.0]], mu=[[0.1, 0.2]], sigma=[0.0], start=[1, 2], dt=1.0
    )
    np.testing.assert_allclose(prices[-1], [np.exp(0.2), 2 * np.exp(0.4)])


@pytest.mark.parametrize(
    "call",
    [
        lambda: gbm_prices(0),
        lambda: gbm_prices(5, start=0),
        lambda: gbm_prices(5, sigma=-0.1),
        lambda: gbm_prices(5, start=[1, 2], mu=[0, 0, 0]),
        lambda: gbm_prices(5, correlation=[[1, 0.5], [0.4, 1]]),
        lambda: gbm_prices(5, correlation=[[1, 2], [2, 1]]),
        lambda: ar1_prices(5, phi=1.0),
        lambda: regime_switching_prices(
            5, transition=[[0.5, 0.4], [0, 1]], mu=[0, 0], sigma=[1, 1]
        ),
        lambda: regime_switching_prices(5, transition=[[1.0]], mu=[0, 0], sigma=[1, 1]),
    ],
)
def test_bad_parameters_raise(call):
    with pytest.raises(ValueError):
        call()

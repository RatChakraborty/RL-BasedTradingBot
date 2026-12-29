import numpy as np
import pandas as pd
import pytest

from tradingbot.features import (
    assert_causal,
    expanding_standardize,
    log_returns,
    momentum,
    rolling_volatility,
    rolling_zscore,
    rsi,
    stack_features,
)


@pytest.fixture
def prices():
    steps = np.random.default_rng(0).normal(0, 0.02, size=(120, 2))
    return 100 * np.exp(np.cumsum(steps, axis=0))


FEATURES = {
    "log_returns": log_returns,
    "momentum": lambda p: momentum(p, 10),
    "volatility": lambda p: rolling_volatility(p, 10),
    "zscore": lambda p: rolling_zscore(p, 10),
    "rsi": rsi,
    "standardized": lambda p: expanding_standardize(momentum(p, 5)),
}


@pytest.mark.parametrize("name", FEATURES)
def test_every_feature_is_causal(name, prices):
    assert_causal(FEATURES[name], prices, n_checks=120)


@pytest.mark.parametrize(
    "leaky",
    [
        lambda p: (p - p.mean(axis=0)) / p.std(axis=0),
        lambda p: pd.DataFrame(p).rolling(5, center=True).mean().to_numpy(),
        lambda p: pd.DataFrame(p).shift(-1).to_numpy(),
        lambda p: pd.DataFrame(p).rolling(5).mean().bfill().to_numpy(),
    ],
    ids=["full-sample z-score", "centred window", "next price", "backward fill"],
)
def test_check_catches_leaks(leaky, prices):
    with pytest.raises(AssertionError, match="changes when prices after"):
        assert_causal(leaky, prices)


def test_momentum_by_hand():
    p = np.array([[1.0], [2.0], [8.0]])
    np.testing.assert_allclose(momentum(p, 2)[:, 0], [np.nan, np.nan, np.log(8)])
    np.testing.assert_allclose(log_returns(p)[:, 0], [np.nan, np.log(2), np.log(4)])


def test_volatility_by_hand():
    p = np.exp(np.array([[0.0], [1.0], [4.0], [5.0]]))  # Log returns 1, 3, 1.
    root2 = np.sqrt(2)
    np.testing.assert_allclose(rolling_volatility(p, 2)[:, 0], [np.nan, np.nan, root2, root2])


def test_zscore_by_hand():
    p = np.exp(np.array([[0.0], [0.0], [3.0]]))
    # Mean 1 and sample deviation sqrt(3), so the last row is 2 / sqrt(3).
    np.testing.assert_allclose(rolling_zscore(p, 3)[-1, 0], 2 / np.sqrt(3))


def test_rsi_by_hand():
    p = np.array([[10.0], [12.0], [11.0], [14.0]])
    # First two changes average to gain 1 and loss 0.5. The next gain is 3, so the smoothed
    # gain is 2 and the smoothed loss is 0.25.
    np.testing.assert_allclose(rsi(p, 2)[:, 0], [np.nan, np.nan, 100 / 1.5, 100 * 2 / 2.25])


def test_flat_and_one_way_prices():
    flat = np.full((30, 1), 5.0)
    assert rolling_zscore(flat, 5)[-1, 0] == 0
    assert rolling_volatility(flat, 5)[-1, 0] == 0
    assert rsi(flat, 5)[-1, 0] == 50
    rising = np.arange(1.0, 31.0)[:, None]
    assert rsi(rising, 5)[-1, 0] == 100
    assert rsi(rising[::-1], 5)[-1, 0] == 0


def test_expanding_standardize_matches_a_direct_calculation(prices):
    values = momentum(prices, 5)
    z = expanding_standardize(values, min_periods=20)
    assert np.isnan(z[:24]).all() and np.isfinite(z[24:]).all()
    for t in (24, 60, 119):
        past = values[5 : t + 1]
        np.testing.assert_allclose(z[t], (past[-1] - past.mean(axis=0)) / past.std(axis=0, ddof=1))


def test_expanding_standardize_rejects_a_gap():
    values = np.arange(40.0)
    values[30] = np.nan
    with pytest.raises(ValueError, match="after its warm-up"):
        expanding_standardize(values)


def test_short_history_is_all_nan():
    p = np.array([[1.0], [2.0]])
    for feature in (momentum(p, 5), rolling_volatility(p, 5), rolling_zscore(p, 5), rsi(p, 5)):
        assert feature.shape == (2, 1) and np.isnan(feature).all()


def test_stack_features(prices):
    stacked = stack_features(log_returns(prices), rsi(prices))
    assert stacked.shape == (120, 2, 2)
    np.testing.assert_array_equal(stacked[..., 1], rsi(prices))


@pytest.mark.parametrize("bad", [np.ones(5), -np.ones((5, 1)), np.full((5, 1), np.nan)])
def test_bad_prices_raise(bad):
    with pytest.raises(ValueError):
        log_returns(bad)

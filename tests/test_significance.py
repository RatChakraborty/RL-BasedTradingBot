import math

import numpy as np
import pytest

from tradingbot.significance import (
    bootstrap_interval,
    deflated_sharpe,
    expected_max_sharpe,
    probabilistic_sharpe,
    sharpe,
    stationary_bootstrap_rows,
)


def ar1(phi, n, rng):
    x = np.zeros(n)
    noise = rng.normal(size=n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + noise[t]
    return x


def test_deflated_sharpe_paper_example():
    """The worked example in Bailey and Lopez de Prado (2014).

    An annual Sharpe ratio of 2.5 over 1250 days of 250 a year, skew -3, kurtosis 10 and an
    annual variance of 0.5 across trials. The expected values are the ones the paper prints.
    """

    def confidence(trials, **moments):
        threshold = expected_max_sharpe(trials, 0.5 / 250)
        return probabilistic_sharpe(2.5 / math.sqrt(250), 1250, benchmark=threshold, **moments)

    assert expected_max_sharpe(100, 0.5 / 250) == pytest.approx(0.1132, abs=5e-5)
    assert confidence(100, skew=-3, kurtosis=10) == pytest.approx(0.9004, abs=5e-5)
    assert confidence(46, skew=-3, kurtosis=10) == pytest.approx(0.9505, abs=5e-5)
    assert confidence(88) == pytest.approx(0.9505, abs=5e-5)


def test_expected_max_matches_simulation():
    rng = np.random.default_rng(0)
    best = rng.normal(0, 0.1, size=(20_000, 50)).max(axis=1).mean()
    assert expected_max_sharpe(50, 0.01) == pytest.approx(best, rel=0.02)
    assert expected_max_sharpe(1, 0.01) == 0


def test_probabilistic_sharpe_by_hand():
    assert probabilistic_sharpe(0.1, 101, benchmark=0.1) == pytest.approx(0.5)
    # The score is 0.1 * 10 / sqrt(1 + 0.005).
    z = 1 / math.sqrt(1.005)
    assert probabilistic_sharpe(0.1, 101) == pytest.approx(0.5 * (1 + math.erf(z / math.sqrt(2))))


def test_probabilistic_sharpe_is_calibrated():
    # With a true Sharpe ratio of zero the confidence should be uniform, so 5% pass 0.95.
    rng = np.random.default_rng(1)
    passed = [probabilistic_sharpe(sharpe(rng.normal(size=250)), 250) > 0.95 for _ in range(4000)]
    assert np.mean(passed) == pytest.approx(0.05, abs=0.012)


def test_deflated_sharpe_uses_the_moments_of_the_returns():
    returns = np.array([0.02, 0.01, -0.03, 0.04, 0.01, 0.00])
    d = returns - returns.mean()
    s = math.sqrt((d**2).mean())
    trials = [0.1, -0.2, sharpe(returns)]
    expected = probabilistic_sharpe(
        sharpe(returns),
        6,
        benchmark=expected_max_sharpe(3, np.var(trials, ddof=1)),
        skew=(d**3).mean() / s**3,
        kurtosis=(d**4).mean() / s**4,
    )
    assert deflated_sharpe(returns, trials) == pytest.approx(expected)


def test_picking_the_best_of_many_random_strategies():
    """Selecting the luckiest of 50 fools the plain test much more often than the deflated one."""
    rng = np.random.default_rng(2)
    plain, deflated = 0, 0
    for _ in range(300):
        returns = rng.normal(size=(250, 50))
        sharpes = returns.mean(axis=0) / returns.std(axis=0, ddof=1)
        best = int(np.argmax(sharpes))
        plain += probabilistic_sharpe(sharpes[best], 250) > 0.95
        deflated += deflated_sharpe(returns[:, best], sharpes) > 0.95
    assert plain / 300 > 0.85
    assert deflated / 300 < 0.05


def test_bootstrap_rows_have_the_requested_mean_run():
    rng = np.random.default_rng(3)
    rows = stationary_bootstrap_rows(200_000, mean_block=10, rng=rng)
    assert rows.min() >= 0 and rows.max() < 200_000
    breaks = (np.diff(rows) % 200_000 != 1).mean()
    assert breaks == pytest.approx(0.1, abs=0.005)
    single = stationary_bootstrap_rows(1000, mean_block=1, rng=rng)
    assert (np.diff(single) == 1).mean() < 0.02


def test_blocks_widen_the_interval_for_dependent_returns():
    x = ar1(0.7, 2000, np.random.default_rng(4))
    # The standard error of the mean is about 1 / (1 - phi) / sqrt(n) for this process.
    truth = 2 * 1.96 / 0.3 / math.sqrt(2000)
    by_row = bootstrap_interval(x, np.mean, mean_block=1, n_resamples=800, seed=0)
    by_block = bootstrap_interval(x, np.mean, mean_block=50, n_resamples=800, seed=0)
    assert by_block.high - by_block.low == pytest.approx(truth, rel=0.25)
    assert by_row.high - by_row.low < 0.6 * truth


def test_paired_columns_are_resampled_together():
    x = np.random.default_rng(5).normal(size=400)
    pair = np.column_stack([x + 0.1, x])
    result = bootstrap_interval(pair, lambda r: (r[:, 0] - r[:, 1]).mean(), n_resamples=50, seed=0)
    assert result == pytest.approx((0.1, 0.1, 0.1))


def test_interval_repeats_with_a_seed():
    x = np.random.default_rng(6).normal(0.1, 1, 200)
    a = bootstrap_interval(x, n_resamples=100, seed=1)
    assert a == bootstrap_interval(x, n_resamples=100, seed=1)
    assert a.low < a.estimate < a.high
    assert a.estimate == sharpe(x)


def test_errors():
    assert math.isnan(sharpe([0.1, 0.1]))
    rng = np.random.default_rng(0)
    for call in (
        lambda: sharpe([0.1]),
        lambda: deflated_sharpe([0.1, 0.1], [0.1]),
        lambda: deflated_sharpe([0.1, 0.2], []),
        lambda: expected_max_sharpe(0, 1),
        lambda: probabilistic_sharpe(2.0, 100, skew=5, kurtosis=3),
        lambda: stationary_bootstrap_rows(10, mean_block=0.5, rng=rng),
        lambda: bootstrap_interval([0.1, 0.1, 0.1], n_resamples=5),
        lambda: bootstrap_interval([0.1, 0.2], level=1.0),
    ):
        with pytest.raises(ValueError):
            call()

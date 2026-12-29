import numpy as np
import pytest

from tradingbot import metrics as m

RETURNS = np.array([0.10, -0.20, 0.05, 0.05])


def test_growth_by_hand():
    final = 1.1 * 0.8 * 1.05 * 1.05
    np.testing.assert_allclose(m.equity_curve(RETURNS), [1, 1.1, 0.88, 0.924, 0.9702])
    assert m.total_return(RETURNS) == pytest.approx(final - 1)
    # Four quarters make one year. Two years of them square-root the growth.
    assert m.annual_return(RETURNS, periods=4) == pytest.approx(final - 1)
    assert m.annual_return(RETURNS, periods=2) == pytest.approx(final**0.5 - 1)


def test_risk_ratios_by_hand():
    r = np.array([0.03, -0.01, 0.01])  # Mean 0.01 and sample deviation 0.02.
    assert m.annual_volatility(r, periods=4) == pytest.approx(0.04)
    assert m.sharpe_ratio(r, periods=4) == pytest.approx(1.0)
    assert m.sharpe_ratio(r, periods=4, risk_free=0.005) == pytest.approx(0.5)
    # The only shortfall is 0.01, so the downside deviation is 0.01 / sqrt(3).
    assert m.sortino_ratio(r, periods=1) == pytest.approx(np.sqrt(3))


def test_drawdown_by_hand():
    depth, peak, trough = m.max_drawdown(RETURNS)
    assert depth == pytest.approx(0.2)
    assert (peak, trough) == (1, 2)
    assert m.calmar_ratio(RETURNS, periods=4) == pytest.approx((0.9702 - 1) / 0.2)


def test_a_first_step_loss_counts_as_drawdown():
    assert m.max_drawdown([-0.5, 0.1]) == pytest.approx((0.5, 0, 1))


def test_drawdown_matches_brute_force():
    r = np.random.default_rng(0).normal(0, 0.03, 60)
    equity = m.equity_curve(r)
    worst = max(1 - equity[j] / equity[i] for i in range(61) for j in range(i, 61))
    result = m.max_drawdown(r)
    assert result.depth == pytest.approx(worst)
    assert 1 - equity[result.trough] / equity[result.peak] == pytest.approx(worst)


def test_hit_rate_ignores_idle_steps():
    assert m.hit_rate([0.1, 0, 0, -0.1, 0.2]) == pytest.approx(2 / 3)
    assert np.isnan(m.hit_rate([0, 0]))


def test_expected_shortfall_by_hand():
    r = np.arange(-10, 10) / 100
    assert m.expected_shortfall(r, 0.05) == pytest.approx(0.10)
    assert m.expected_shortfall(r, 0.10) == pytest.approx(0.095)
    assert m.expected_shortfall(r, 0.12) == pytest.approx(0.09)  # 2.4 steps round up to 3.
    assert m.expected_shortfall(np.full(100, 0.01)) == pytest.approx(-0.01)


def test_undefined_ratios_are_nan():
    constant = np.full(10, 0.01)
    assert np.isnan(m.sharpe_ratio(constant))
    assert np.isnan(m.sortino_ratio(constant))
    assert np.isnan(m.calmar_ratio(constant))
    assert np.isnan(m.sharpe_ratio([0.01]))
    assert np.isnan(m.annual_volatility([0.01]))


def test_total_loss():
    assert m.total_return([0.1, -1.0, 0.0]) == -1
    assert m.max_drawdown([0.1, -1.0, 0.0]).depth == 1


def test_summary_uses_the_same_numbers():
    summary = m.summarize(RETURNS, periods=4)
    assert summary["sharpe"] == m.sharpe_ratio(RETURNS, 4)
    assert summary["max_drawdown"] == pytest.approx(0.2)
    assert len(summary) == 9


@pytest.mark.parametrize("bad", [[], [np.nan], [-1.5], [[0.1, 0.2]]])
def test_bad_returns_raise(bad):
    with pytest.raises(ValueError):
        m.total_return(bad)

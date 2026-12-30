"""Transaction costs in basis points of the amount traded.

``CostModel.cost_bps`` returns shape (T, N), one rate per asset and row, for a book of a given
size. Row t is the cost of trading at the close of t and uses volume and volatility known then.

Market impact follows ``coefficient * daily volatility * participation ** exponent``, where
participation is the traded amount over average daily volume. The square root is a common
choice and Toth et al. (2011), https://arxiv.org/abs/1105.1694, give a theory and data for it.
Almgren, Thum, Hauptmann and Li (2005) reject the square root in favour of an exponent of 3/5
for temporary impact on US stocks, so ``impact_exponent`` is a parameter. The coefficient is a
guess until it is fitted to real fills.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def half_spread_bps(bid, ask) -> np.ndarray:
    """Cost of crossing from the mid price to the quote, in basis points of the mid."""
    bid, ask = np.asarray(bid, dtype=float), np.asarray(ask, dtype=float)
    if not ((bid > 0) & (ask >= bid)).all():
        raise ValueError("quotes need 0 < bid <= ask")
    return (ask - bid) / (ask + bid) * 1e4


def trailing_dollar_volume(close, volume, window: int = 20) -> np.ndarray:
    """Mean of ``close * volume`` over the last ``window`` rows including t. NaN before that."""
    traded = np.asarray(close, dtype=float) * np.asarray(volume, dtype=float)
    if traded.ndim != 2 or window < 1:
        raise ValueError("close and volume must have shape (T, N) and window must be positive")
    out = np.full(traded.shape, np.nan)
    if len(traded) >= window:
        out[window - 1 :] = sliding_window_view(traded, window, axis=0).mean(axis=-1)
    return out


@dataclass(frozen=True)
class CostModel:
    """Commission plus half the spread plus market impact."""

    commission_bps: float = 0.0
    half_spread_bps: float = 0.0
    impact_coefficient: float = 0.0
    impact_exponent: float = 0.5

    def __post_init__(self):
        for name in ("commission_bps", "half_spread_bps", "impact_coefficient"):
            if not (np.isfinite(getattr(self, name)) and getattr(self, name) >= 0):
                raise ValueError(f"{name} must be finite and must not be negative")
        if not 0 < self.impact_exponent <= 1:
            raise ValueError("impact_exponent must lie in (0, 1]")

    def cost_bps(self, traded_weight, *, equity=None, dollar_volume=None, volatility=None):
        """Cost rate for each trade, in basis points of the amount traded.

        traded_weight: shape (T, N), the change in weight at each row. The sign is ignored.
        equity: book size in the currency of the prices, a scalar or shape (T,).
        dollar_volume: shape (T, N), average traded value per day.
        volatility: shape (T, N), daily standard deviation of returns, so 0.02 means 2%.

        The last three are only needed when ``impact_coefficient`` is not zero. They may be NaN
        where nothing trades. Trading an asset with no volume raises an error.
        """
        traded = np.abs(np.asarray(traded_weight, dtype=float))
        if traded.ndim != 2 or not np.isfinite(traded).all():
            raise ValueError("traded_weight must be finite with shape (T, N)")
        rate = np.full(traded.shape, self.commission_bps + self.half_spread_bps)
        if self.impact_coefficient == 0:
            return rate
        if equity is None or dollar_volume is None or volatility is None:
            raise ValueError("impact needs equity, dollar_volume and volatility")
        equity = np.asarray(equity, dtype=float)
        equity = np.broadcast_to(equity[:, None] if equity.ndim == 1 else equity, traded.shape)
        volume = np.broadcast_to(np.asarray(dollar_volume, dtype=float), traded.shape)
        volatility = np.broadcast_to(np.asarray(volatility, dtype=float), traded.shape)
        active = traded > 0
        usable = (volume > 0) & (volatility >= 0) & (equity > 0) & np.isfinite(volume * volatility)
        if (active & ~usable).any():
            t, i = np.argwhere(active & ~usable)[0]
            raise ValueError(
                f"row {t}, asset {i} trades without a usable equity, volume or volatility"
            )
        participation = traded[active] * equity[active] / volume[active]
        impact = self.impact_coefficient * volatility[active] * participation**self.impact_exponent
        rate[active] += impact * 1e4
        return rate

    def cost_fraction(self, traded_weight, **market) -> np.ndarray:
        """Total cost of each row as a fraction of equity, shape (T,)."""
        rate = self.cost_bps(traded_weight, **market)
        return (np.abs(np.asarray(traded_weight, dtype=float)) * rate).sum(axis=1) / 1e4

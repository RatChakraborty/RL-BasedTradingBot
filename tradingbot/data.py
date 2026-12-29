"""Load OHLCV bars from CSV files and reject bad ones.

A frame has a sorted, unique ``DatetimeIndex`` and the float columns ``open``, ``high``,
``low``, ``close`` and ``volume``. ``align_prices`` turns several frames into one price
table of shape (T, N), one row per date and one column per asset.

Nothing here fills gaps. A forward fill invents a tradable price on a day with no trade and
a backward fill leaks the future, so missing data raises an error and the caller decides.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

COLUMNS = ("open", "high", "low", "close", "volume")
PRICE_COLUMNS = ("open", "high", "low", "close")


def load_ohlcv(path, *, date_column: str = "date", adjust: bool = False) -> pd.DataFrame:
    """Read one asset's bars, sort them by date and validate them.

    Column names are matched without regard to case, and spaces count as underscores, so
    ``Adj Close`` becomes ``adj_close``. With ``adjust=True`` the four price columns are
    scaled by ``adj_close / close``, which removes the jumps that splits and dividends leave
    in raw prices. Volume is left as it is in the file.
    """
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    needed = [date_column.lower(), *COLUMNS] + (["adj_close"] if adjust else [])
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")

    index = pd.DatetimeIndex(pd.to_datetime(raw[date_column.lower()]), name="date")
    frame = raw[needed[1:]].apply(pd.to_numeric).astype(float).set_axis(index)
    if adjust:
        factor = frame.pop("adj_close") / frame["close"]
        frame[list(PRICE_COLUMNS)] = frame[list(PRICE_COLUMNS)].mul(factor, axis=0)
    return validate_ohlcv(frame.sort_index(kind="stable"))


def validate_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` if every bar is usable, else raise one error listing each problem."""
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("the index must be a DatetimeIndex")
    if frame.empty:
        raise ValueError("there are no bars")

    values = frame[list(COLUMNS)]
    prices = values[list(PRICE_COLUMNS)]
    body = values[["open", "close"]]
    not_finite = ~np.isfinite(values.to_numpy(dtype=float)).all(axis=1)
    checks = {
        "missing date": frame.index.isna(),
        "duplicate date": frame.index.duplicated(),
        "missing or infinite value": not_finite,
        "price at or below zero": (prices <= 0).any(axis=1).to_numpy(),
        "negative volume": (values["volume"] < 0).to_numpy(),
        "high below open, close or low": (
            values["high"] < values[["open", "close", "low"]].max(axis=1)
        ).to_numpy(),
        "low above open or close": (values["low"] > body.min(axis=1)).to_numpy(),
    }
    problems = [
        f"{name} in {int(bad.sum())} bar(s), first at {frame.index[int(np.argmax(bad))]}"
        for name, bad in checks.items()
        if bad.any()
    ]
    if not checks["missing date"].any() and not frame.index.is_monotonic_increasing:
        problems.append("dates are not in increasing order")
    if problems:
        raise ValueError("; ".join(problems))
    return frame


def align_prices(
    frames: Mapping[str, pd.DataFrame], *, column: str = "close", on_gap: str = "raise"
) -> pd.DataFrame:
    """Combine one column of several assets into a (T, N) table without filling anything.

    ``on_gap="raise"`` rejects assets whose dates differ. ``on_gap="drop"`` returns only the
    dates that every asset has. Dropping rows makes some returns span more than one bar, so it
    is a choice the caller has to make.
    """
    if on_gap not in ("raise", "drop"):
        raise ValueError("on_gap must be 'raise' or 'drop'")
    if not frames:
        raise ValueError("no assets were given")
    table = pd.concat({name: frame[column] for name, frame in frames.items()}, axis=1)
    table = table.sort_index()
    gaps = table.isna()
    if gaps.to_numpy().any():
        if on_gap == "raise":
            counts = {name: int(n) for name, n in gaps.sum().items() if n}
            raise ValueError(f"assets do not share the same dates, missing rows: {counts}")
        table = table[~gaps.any(axis=1)]
        if table.empty:
            raise ValueError("the assets have no dates in common")
    return table

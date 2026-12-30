import numpy as np
import pandas as pd
import pytest

from tradingbot.data import align_prices, load_ohlcv, validate_ohlcv

CSV = """Date,Open,High,Low,Close,Adj Close,Volume
2024-01-04,52,53,50,51,51,300
2024-01-02,100,104,98,102,51,100
2024-01-03,102,106,101,104,52,200
"""


def bars(closes, start="2024-01-02"):
    close = np.asarray(closes, dtype=float)
    index = pd.date_range(start, periods=len(close), freq="D")
    return pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 10.0},
        index=index,
    )


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "asset.csv"
    path.write_text(CSV)
    return path


def test_load_sorts_and_normalises_columns(csv_path):
    frame = load_ohlcv(csv_path)
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    assert frame.index.is_monotonic_increasing
    assert frame["close"].tolist() == [102, 104, 51]


def test_adjust_removes_the_split_jump(csv_path):
    raw = load_ohlcv(csv_path)
    adjusted = load_ohlcv(csv_path, adjust=True)
    assert raw["close"].pct_change().iloc[-1] == pytest.approx(51 / 104 - 1)
    assert adjusted["close"].tolist() == [51, 52, 51]
    # The whole bar is scaled by the same factor, 51/102 on the first day.
    assert adjusted.iloc[0][["open", "high", "low"]].tolist() == [50, 52, 49]
    assert adjusted["volume"].tolist() == [100, 200, 300]


def test_load_names_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("date,open,high,low,close\n2024-01-02,1,1,1,1\n")
    with pytest.raises(ValueError, match="volume"):
        load_ohlcv(path)
    with pytest.raises(ValueError, match="adj_close"):
        load_ohlcv(path, adjust=True)


def test_load_rejects_text_in_a_price(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("date,open,high,low,close,volume\n2024-01-02,1,1,1,n/k,5\n")
    with pytest.raises(ValueError):
        load_ohlcv(path)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("close", np.nan, "missing or infinite"),
        ("open", np.inf, "missing or infinite"),
        ("low", 0.0, "at or below zero"),
        ("volume", -1.0, "negative volume"),
        ("high", 10.5, "high below"),
        ("low", 11.5, "low above"),
    ],
)
def test_validate_reports_the_bar(column, value, message):
    frame = bars([10, 11, 12])
    frame.loc[frame.index[1], column] = value
    with pytest.raises(ValueError, match=message) as error:
        validate_ohlcv(frame)
    assert "2024-01-03" in str(error.value)


def test_validate_reports_every_problem_at_once():
    frame = bars([10, 11, 12])
    frame.iloc[0, frame.columns.get_loc("volume")] = -1
    frame.iloc[2, frame.columns.get_loc("close")] = np.nan
    with pytest.raises(ValueError, match="missing or infinite.*negative volume"):
        validate_ohlcv(frame)


def test_validate_rejects_duplicate_and_unsorted_dates():
    frame = bars([10, 11, 12])
    with pytest.raises(ValueError, match="duplicate date"):
        validate_ohlcv(frame.iloc[[0, 1, 1, 2]])
    with pytest.raises(ValueError, match="increasing order"):
        validate_ohlcv(frame.iloc[::-1])


def test_align_refuses_to_guess_missing_prices():
    frames = {"A": bars([1.5, 2.5, 3.5]), "B": bars([5, 6, 7], start="2024-01-03")}
    with pytest.raises(ValueError, match=r"'A': 1.*'B': 1"):
        align_prices(frames)
    table = align_prices(frames, on_gap="drop")
    assert table.to_numpy().tolist() == [[2.5, 5.0], [3.5, 6.0]]


def test_align_same_dates():
    table = align_prices({"A": bars([2, 3]), "B": bars([5, 6])})
    assert table.shape == (2, 2)
    assert list(table.columns) == ["A", "B"]
    assert align_prices({"A": bars([2, 3])}, column="high")["A"].tolist() == [3, 4]


def test_align_rejects_disjoint_assets():
    frames = {"A": bars([2, 3]), "B": bars([5, 6], start="2025-01-01")}
    with pytest.raises(ValueError, match="no dates in common"):
        align_prices(frames, on_gap="drop")

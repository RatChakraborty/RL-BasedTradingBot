import numpy as np
import pytest

from tradingbot.splits import purged_kfold_splits, walk_forward_splits


def label_steps(rows, horizon):
    """The set of price steps that the labels of ``rows`` cover."""
    return {t + k for t in rows for k in range(1, horizon + 1)}


def as_lists(splits):
    return [(train.tolist(), test.tolist()) for train, test in splits]


def test_rolling_splits_by_hand():
    splits = as_lists(walk_forward_splits(10, train_size=4, test_size=2))
    assert splits == [
        ([0, 1, 2, 3], [4, 5]),
        ([2, 3, 4, 5], [6, 7]),
        ([4, 5, 6, 7], [8, 9]),
    ]


def test_gap_covers_horizon_and_embargo():
    # A three-step label at row 3 ends at row 6, so testing starts at 6. One more for embargo.
    splits = as_lists(walk_forward_splits(9, train_size=4, test_size=2, horizon=3, embargo=1))
    assert splits == [([0, 1, 2, 3], [7, 8])]


def test_expanding_and_custom_step():
    splits = as_lists(walk_forward_splits(8, train_size=3, test_size=2, step=1, expanding=True))
    assert [test for _, test in splits] == [[3, 4], [4, 5], [5, 6], [6, 7]]
    assert [len(train) for train, _ in splits] == [3, 4, 5, 6]


@pytest.mark.parametrize("horizon", [1, 2, 5])
@pytest.mark.parametrize("embargo", [0, 3])
@pytest.mark.parametrize("expanding", [False, True])
def test_walk_forward_labels_are_known_before_testing(horizon, embargo, expanding):
    splits = list(
        walk_forward_splits(
            100, train_size=20, test_size=7, horizon=horizon, embargo=embargo, expanding=expanding
        )
    )
    assert len(splits) > 5
    for train, test in splits:
        assert train[-1] + horizon + embargo == test[0]
        assert not label_steps(train, horizon) & label_steps(test, horizon)


def test_walk_forward_test_blocks_join_up():
    tested = np.concatenate([t for _, t in walk_forward_splits(50, train_size=10, test_size=8)])
    assert tested.tolist() == list(range(10, 50))


@pytest.mark.parametrize("horizon", [1, 3])
@pytest.mark.parametrize("embargo", [0, 2])
def test_kfold_keeps_every_row_that_does_not_overlap(horizon, embargo):
    n = 23
    tested = []
    for train, test in purged_kfold_splits(n, n_splits=4, horizon=horizon, embargo=embargo):
        steps = label_steps(test, horizon)
        expected = [
            t
            for t in range(n)
            if not label_steps([t], horizon) & steps
            and not test[-1] < t < test[-1] + horizon + embargo
        ]
        assert train.tolist() == expected
        tested.extend(test.tolist())
    assert tested == list(range(n))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"train_size": 0, "test_size": 2},
        {"train_size": 5, "test_size": 0},
        {"train_size": 5, "test_size": 2, "step": 0},
        {"train_size": 5, "test_size": 2, "horizon": 0},
        {"train_size": 5, "test_size": 2, "embargo": -1},
        {"train_size": 9, "test_size": 2},
    ],
)
def test_walk_forward_errors_appear_at_the_call(kwargs):
    with pytest.raises(ValueError):
        walk_forward_splits(10, **kwargs)


def test_kfold_errors_appear_at_the_call():
    for kwargs in ({"n_splits": 1}, {"n_splits": 11}, {"horizon": 0}, {"embargo": -1}):
        with pytest.raises(ValueError):
            purged_kfold_splits(10, **kwargs)

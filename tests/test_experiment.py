import json

import numpy as np
import pandas as pd
import pytest

from tradingbot.experiment import (
    ExperimentConfig,
    expand_grid,
    interquartile_mean,
    run_seeds,
    summarize_runs,
)


def noisy(params, seed):
    return {"score": params["level"] + np.random.default_rng(seed).normal()}


def test_one_row_per_seed_and_repeatable():
    config = ExperimentConfig("demo", {"level": 3}, seeds=(7, 1))
    table = run_seeds(config, noisy)
    assert table.index.tolist() == [7, 1]
    assert table.loc[7, "score"] == noisy({"level": 3}, 7)["score"]
    pd.testing.assert_frame_equal(table, run_seeds(config, noisy))


def test_key_follows_parameters_but_not_order_or_seeds():
    a = ExperimentConfig("demo", {"x": 1, "y": 2})
    assert a.key == ExperimentConfig("demo", {"y": 2, "x": 1}, seeds=(9,)).key
    assert a.key != ExperimentConfig("demo", {"x": 1, "y": 3}).key
    assert a.key != ExperimentConfig("other", {"x": 1, "y": 2}).key


def test_config_does_not_share_state():
    source = {"layers": [1, 2]}
    config = ExperimentConfig("demo", source, seeds=(0, 1))
    source["layers"].append(3)
    assert config.params == {"layers": [1, 2]}

    def edits_its_params(params, seed):
        params["layers"].append(seed)
        return {"n": len(params["layers"])}

    assert run_seeds(config, edits_its_params)["n"].tolist() == [3, 3]
    assert config.params == {"layers": [1, 2]}


def test_config_from_json(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"name": "demo", "params": {"x": 1}, "seeds": [3, 4]}))
    assert ExperimentConfig.from_json(path) == ExperimentConfig("demo", {"x": 1}, (3, 4))
    path.write_text(json.dumps({"name": "demo", "sedes": [3]}))
    with pytest.raises(TypeError):
        ExperimentConfig.from_json(path)


def test_grid():
    configs = expand_grid(ExperimentConfig("demo", {"a": 0, "c": 5}), {"a": [1, 2], "b": [3, 4]})
    assert [c.params for c in configs] == [
        {"a": 1, "c": 5, "b": 3},
        {"a": 1, "c": 5, "b": 4},
        {"a": 2, "c": 5, "b": 3},
        {"a": 2, "c": 5, "b": 4},
    ]
    assert len({c.key for c in configs}) == 4


def test_results_file(tmp_path):
    config = ExperimentConfig("demo", {"x": 1}, seeds=(0, 1))
    calls = []

    def run(params, seed):
        calls.append(seed)
        return {"sharpe": float("nan") if seed else 0.5}

    run_seeds(config, run, out_dir=tmp_path / "results")
    (path,) = (tmp_path / "results").iterdir()
    assert path.name == f"demo-{config.key}.json"
    record = json.loads(path.read_text())
    assert record["params"] == {"x": 1} and record["seeds"] == [0, 1]
    assert record["results"] == [{"sharpe": 0.5}, {"sharpe": None}]

    # A second run must not replace the file, and must say so before spending time on training.
    before = path.read_text()
    with pytest.raises(FileExistsError):
        run_seeds(config, run, out_dir=tmp_path / "results")
    assert path.read_text() == before and calls == [0, 1]


def test_a_failing_seed_is_not_skipped(tmp_path):
    def run(params, seed):
        if seed == 1:
            raise RuntimeError("diverged")
        return {"score": 1}

    with pytest.raises(RuntimeError, match="diverged"):
        run_seeds(ExperimentConfig("demo", seeds=(0, 1)), run, out_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_seeds_must_report_the_same_metrics():
    with pytest.raises(ValueError, match="different metrics"):
        run_seeds(ExperimentConfig("demo", seeds=(0, 1)), lambda p, s: {f"m{s}": 1})


def test_interquartile_mean_by_hand():
    assert interquartile_mean([100, 2, 3, -50]) == pytest.approx(2.5)
    # Five values keep 2.5 of weight, which is 0.75, 1 and 0.75 on the middle three.
    assert interquartile_mean([0, 1, 2, 4, 9]) == pytest.approx((0.75 * 1 + 2 + 0.75 * 4) / 2.5)
    assert interquartile_mean([7]) == 7
    assert np.isnan(interquartile_mean([1, np.nan]))


def test_summary():
    table = pd.DataFrame({"a": [1.0, 2.0, 3.0, 6.0], "b": [1.0, np.nan, 1.0, 1.0]})
    summary = summarize_runs(table)
    row = summary.loc["a"]
    assert (row["runs"], row["mean"], row["iqm"], row["worst"], row["best"]) == (4, 3, 2.5, 1, 6)
    assert row["std"] == pytest.approx(np.std([1, 2, 3, 6], ddof=1))
    assert row["low"] < 2.5 < row["high"]
    # A seed with an undefined metric shows up in the summary instead of being averaged away.
    assert np.isnan(summary.loc["b", ["mean", "iqm", "low", "worst"]].astype(float)).all()


@pytest.mark.parametrize(
    "kwargs",
    [{"name": "a/b"}, {"name": ""}, {"name": "a", "seeds": ()}, {"name": "a", "seeds": (1, 1)}],
)
def test_bad_configs_raise(kwargs):
    with pytest.raises(ValueError):
        ExperimentConfig(**kwargs)

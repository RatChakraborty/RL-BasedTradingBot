"""Run one configuration over many seeds and write down everything that was run.

Henderson et al. (2018), https://arxiv.org/abs/1709.06560, show that deep RL results move a lot
between seeds. Agarwal et al. (2021), https://arxiv.org/abs/2108.13264, recommend interval
estimates and the interquartile mean over single averages, and ``summarize_runs`` reports both.

An experiment is any function ``run(params, seed)`` that returns a flat dictionary of numbers.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import platform
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExperimentConfig:
    """A name, JSON-friendly parameters and the seeds to run."""

    name: str
    params: Mapping = field(default_factory=dict)
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)

    def __post_init__(self):
        if not self.name or not all(c.isalnum() or c in "-_" for c in self.name):
            raise ValueError("name may only contain letters, digits, - and _")
        # A round trip through JSON copies the parameters and rejects what JSON cannot hold.
        object.__setattr__(self, "params", json.loads(json.dumps(dict(self.params))))
        object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be distinct and there must be at least one")

    @property
    def key(self) -> str:
        """Short hash of the name and parameters. Seeds do not change it."""
        text = json.dumps([self.name, self.params], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:10]

    @classmethod
    def from_json(cls, path) -> ExperimentConfig:
        """Read ``{"name": ..., "params": {...}, "seeds": [...]}``. Unknown fields are errors."""
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def expand_grid(config: ExperimentConfig, grid: Mapping[str, Iterable]) -> list[ExperimentConfig]:
    """One config per combination of the values in ``grid``.

    The length of the list is the number of configurations tried, which any later claim about
    the best one has to account for.
    """
    combos = itertools.product(*(list(values) for values in grid.values()))
    return [
        ExperimentConfig(
            config.name, {**config.params, **dict(zip(grid, combo, strict=True))}, config.seeds
        )
        for combo in combos
    ]


def run_seeds(
    config: ExperimentConfig, run: Callable[[dict, int], Mapping[str, float]], *, out_dir=None
) -> pd.DataFrame:
    """Call ``run`` once per seed and return one row per seed, indexed by seed.

    An exception in any seed stops the experiment. Skipping failed seeds would bias the average
    towards the runs that worked. With ``out_dir`` the config, the results and the library
    versions go to ``<name>-<key>.json``. An existing file is never overwritten.
    """
    path = None
    if out_dir is not None:
        path = Path(out_dir) / f"{config.name}-{config.key}.json"
        if path.exists():
            raise FileExistsError(f"{path} already holds results for this configuration")

    rows = []
    for seed in config.seeds:
        # Each seed gets its own copy, so a run that edits params cannot affect the next one.
        result = dict(run(json.loads(json.dumps(config.params)), seed))
        if rows and result.keys() != rows[0].keys():
            raise ValueError(f"seed {seed} returned different metrics from seed {config.seeds[0]}")
        rows.append({name: float(value) for name, value in result.items()})
    table = pd.DataFrame(rows, index=pd.Index(config.seeds, name="seed"))

    if path is not None:
        record = {
            "name": config.name,
            "params": config.params,
            "seeds": list(config.seeds),
            # NaN is not valid JSON, so an undefined metric is stored as null.
            "results": [
                {k: v if np.isfinite(v) else None if np.isnan(v) else str(v) for k, v in r.items()}
                for r in rows
            ],
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            json.dump(record, file, indent=2, allow_nan=False)
    return table


def interquartile_mean(values) -> float:
    """Mean of the middle half of the values, giving partial weight at the two cut points."""
    values = np.sort(np.asarray(values, dtype=float))
    n = len(values)
    if n == 0 or np.isnan(values).any():
        return float("nan")
    edges = np.arange(n + 1)
    weights = np.clip(np.minimum(edges[1:], 0.75 * n) - np.maximum(edges[:-1], 0.25 * n), 0, None)
    return float(values @ weights / weights.sum())


def summarize_runs(
    table: pd.DataFrame, *, level: float = 0.95, n_resamples: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """One row per metric with its spread over seeds.

    ``low`` and ``high`` bound the interquartile mean with a percentile bootstrap over seeds. With
    only a few seeds that interval is itself rough and tends to be too narrow. It covers the
    luck of training, not the luck of the market period.
    """
    if not len(table) or not 0 < level < 1:
        raise ValueError("the table needs at least one run and level must lie between 0 and 1")
    rng = np.random.default_rng(seed)
    picks = rng.integers(len(table), size=(n_resamples, len(table)))
    rows = {}
    for name in table.columns:
        values = table[name].to_numpy(dtype=float)
        low, high = np.nan, np.nan
        if len(values) > 1 and np.isfinite(values).all():
            draws = [interquartile_mean(values[p]) for p in picks]
            low, high = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
        rows[name] = {
            "runs": len(values),
            "mean": np.mean(values),
            "std": np.std(values, ddof=1) if len(values) > 1 else np.nan,
            "iqm": interquartile_mean(values),
            "low": low,
            "high": high,
            "worst": np.min(values),
            "best": np.max(values),
        }
    return pd.DataFrame.from_dict(rows, orient="index")

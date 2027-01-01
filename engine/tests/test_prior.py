"""The residual's prior learned from all cells at once (#629), against worlds where the truth is known."""

import numpy as np
import pandas as pd
import pytest

from engine.layers import Fit, learn_prior, residual_rates
from engine.maps import build
from sim.worlds import small_hotspot


def _world(seed, shape, mean, n=2000, looks=150, known=0.0):
    """n places with their own rate drawn from a gamma, each looked at `looks` times."""
    rng = np.random.default_rng(seed)
    rate = rng.gamma(shape, mean / shape, n)
    place = np.repeat(np.arange(n), looks)
    hours = np.full(n * looks, known)
    y = rng.poisson(rate[place] + hours)
    return rate, (place, y.astype(float), hours, np.ones(n * looks), n)


def test_the_planted_prior_comes_back():
    for shape, mean, known in ((0.3, 0.01, 0.0), (2.0, 0.05, 0.0), (0.3, 0.02, 0.01)):
        got = np.array([learn_prior(*_world(s, shape, mean, known=known)[1]) for s in range(6)])
        assert np.exp(np.log(got[:, 0]).mean()) == pytest.approx(shape, rel=0.2)
        assert got[:, 1].mean() == pytest.approx(mean, rel=0.1)


def test_only_the_shape_is_learned_around_known_means():
    mean = np.repeat([0.005, 0.05], 1000)
    _, looks = _world(0, 0.5, mean)
    shape, level = learn_prior(*looks, mean)
    assert shape == pytest.approx(0.5, rel=0.2) and level == 1.0


def test_learned_rates_have_honest_intervals_and_the_right_total():
    """The old fixed prior (mean 0.5) adds boats to every quiet place: 3.5 times too many on real data (#567)."""
    inside = []
    for seed in range(5):
        rate, looks = _world(seed, 0.3, 0.01)
        shape, mean = learn_prior(*looks)
        got, lo, hi = residual_rates(*looks, 0.9, mean, shape)
        inside.append(((lo <= rate) & (rate <= hi)).mean())
        assert got.sum() == pytest.approx(rate.sum(), rel=0.1)
        assert residual_rates(*looks, 0.9, 0.5)[0].sum() > 1.5 * rate.sum()
    assert 0.87 <= np.mean(inside) <= 0.93


def test_a_place_never_looked_at_gets_the_prior_back():
    rate, lo, hi = residual_rates([0], [0.0], [0.0], [1.0], 2, 0.9, 0.01, 0.3)
    assert rate[1] == pytest.approx(0.01, rel=0.02) and lo[1] < rate[1] < hi[1]


def test_a_small_hotspot_still_stands_out():
    """As test_maps does with a set prior: 3 hot cells in 100, 20 worlds."""
    hits = 0
    for seed in range(20):
        w = small_hotspot(seed, side=10, n_days=730, normal=0.05, extra=1.0)
        region = pd.Series("r0", index=w.cells["cell_id"])
        at = pd.Series(range(len(region)), index=region.index)
        seen = w.looks["exposure"] * w.looks["p_detect"]
        place = w.looks["cell_id"].map(at)
        shape, mean = learn_prior(place, w.looks["y"], np.zeros(len(place)), seen, len(at))
        none = Fit({"ais_hours": 0.0}, pd.DataFrame())
        out = build(none, w.looks, region, 60, 0.9, mean, shape)
        top = out[out["season"] == "all"].nlargest(3, "residual_rate")["cell_id"]
        hits += len(set(top) & w.truth["hot"])
    assert hits >= 54  # 90% of 60

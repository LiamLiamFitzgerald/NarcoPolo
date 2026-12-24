"""The planted worlds keep the engine/looks shape and the rules the engine depends on."""

import numpy as np
import pandas as pd
import pytest

from core.schemas import check
from sim.worlds import (
    ais_and_dark,
    constant_rate,
    known_plus_residual,
    lane_and_anchorage,
    planted_regions,
    recurring_burst,
    small_hotspot,
)

WORLDS = [
    lambda: constant_rate(0, n_cells=4, n_days=120, rate=0.3),
    lambda: planted_regions(0, n_regions=4, side=10),
    lambda: known_plus_residual(0, n_days=120, beta=0.05, hotspot_rate=0.5),
    lambda: recurring_burst(0, n_regions=4, n_days=120, extra=5.0, period_days=29.53),
    lambda: small_hotspot(0, side=6, n_days=120, normal=0.1, extra=0.5),
    lambda: ais_and_dark(0, side=6, n_days=120, with_ais=0.5, dark=0.05, extra=0.5),
]


@pytest.mark.parametrize("make", WORLDS)
def test_world_looks_are_valid_sparse_and_include_empty_looks(make):
    w = make()
    check("engine/looks", w.looks)
    per_cell = w.looks.groupby("cell_id").size()
    assert (per_cell < 120 / 3).all()  # a look every few days, not daily
    assert (w.looks["y"] == 0).mean() > 0.2
    assert (w.looks["p_detect"] < 0.1).any()


def test_same_seed_same_world():
    a = recurring_burst(5, n_regions=4, n_days=120, extra=5.0, period_days=None)
    b = recurring_burst(5, n_regions=4, n_days=120, extra=5.0, period_days=None)
    assert a.looks.equals(b.looks)


def _seen(w, by):
    """Detections per unit of exposure x p_detect: an unbiased estimate of activity."""
    lk = w.looks.assign(by=w.looks["cell_id"].map(by), e=w.looks["exposure"] * w.looks["p_detect"])
    g = lk.groupby("by")[["y", "e"]].sum()
    return g["y"] / g["e"]


def test_constant_rate_is_the_rate_behind_the_looks():
    w = constant_rate(0, n_cells=200, n_days=365, rate=0.3)
    e = (w.looks["exposure"] * w.looks["p_detect"]).sum()
    assert w.looks["y"].sum() / e == pytest.approx(0.3, rel=0.15)


def test_residual_is_what_the_known_layer_leaves_over():
    w = known_plus_residual(0, n_days=730, beta=0.05, hotspot_rate=0.5)
    lk = w.looks.assign(
        y=w.looks["y"] - 0.05 * w.looks["ais_hours"] * w.looks["exposure"] * w.looks["p_detect"]
    )
    left = _seen(type(w)(w.cells, lk), w.truth["regions"])
    assert np.allclose(left, w.truth["residual"][left.index], atol=0.15)
    assert w.truth["residual"].idxmax() == "hotspot"


def test_planted_regions_are_all_there_and_differ():
    w = planted_regions(0, n_regions=6, side=20)
    assert w.truth["region_id"].nunique() == 6
    rates = np.sort(_seen(w, w.truth["region_id"]))
    assert (np.diff(rates) > 0.2).all()


def test_burst_adds_what_was_planted_and_the_null_adds_nothing():
    """Activity above mu, averaged over 20 worlds: extra x length / period in the planted region, 0 elsewhere."""
    planted, want, others = [], [], []
    for seed in range(20):
        w = recurring_burst(seed, n_regions=20, n_days=3650, extra=20.0, period_days=29.53)
        above = _seen(
            type(w)(w.cells, w.looks.assign(y=w.looks["y"] - w.truth["mu"])), w.truth["regions"]
        )
        planted.append(above[w.truth["region"]])
        want.append(20.0 * w.truth["length_days"] / 29.53)
        others.append(above.drop(w.truth["region"]).mean())
    assert np.mean(planted) == pytest.approx(np.mean(want), rel=0.1)
    assert np.mean(others) == pytest.approx(0, abs=0.05)
    null = recurring_burst(3, n_regions=20, n_days=365, extra=20.0, period_days=None)
    assert null.truth["region"] is None
    assert null.looks["y"].sum() == pytest.approx(null.truth["mu"].sum(), rel=0.1)


def test_small_hotspot_adds_only_in_its_three_cells():
    w = small_hotspot(0, side=10, n_days=3650, normal=0.1, extra=0.5)
    rate = _seen(
        w, pd.Series(w.cells["cell_id"].isin(w.truth["hot"]).to_numpy(), w.cells["cell_id"])
    )
    assert len(w.truth["hot"]) == 3
    assert rate[True] == pytest.approx(0.6, rel=0.15) and rate[False] == pytest.approx(0.1, rel=0.1)


def test_lane_and_anchorage_is_valid_presence_and_only_the_anchorage_moves():  # #603
    presence, truth = lane_and_anchorage(0, n_days=20, shift_cells=6)
    check("reference/presence_2km", presence)
    late = pd.to_datetime(presence["date"]) >= pd.Timestamp("2025-01-11")
    for half, planted in zip((presence[~late], presence[late]), truth["anchorage"], strict=True):
        hours = half.groupby(["speed_bin", "cell_id"])["hours"].sum()
        assert set(hours["<2"].nlargest(len(planted)).index) == planted
        assert set(hours["10-15"].nlargest(len(truth["lane"])).index) == truth["lane"]

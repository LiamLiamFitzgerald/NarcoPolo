"""Footprints recovered from detections alone, checked against a simulated satellite's known passes (#562)."""

import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.affinity import rotate
from shapely.geometry import box

from engine.gfw import passes
from sim.worlds import orbit

SWATH_MAX = 280e3
GRID = np.stack(
    np.meshgrid(np.arange(-300e3, 301e3, 20e3), np.arange(-300e3, 301e3, 20e3)), -1
).reshape(-1, 2)


def _looked(p):
    """{(date, hour): which grid points the pass covered}"""
    return {
        (d, h): shapely.contains_xy(f, GRID)
        for d, h, f in zip(p["date"], p["hour"], p["footprint"], strict=True)
    }


@pytest.mark.parametrize("seed", range(5))
def test_recovers_where_the_satellite_looked(seed):
    dets, truth = orbit(seed, n_days=730, shift_day=580)
    want, got = _looked(truth), _looked(passes(dets, SWATH_MAX))
    assert set(got) == set(want)  # every pass that took place, and none that didn't
    w, g = np.array([want[k] for k in want]), np.array([got[k] for k in want])
    assert (w & g).sum() / g.sum() > 0.99  # hardly any look is claimed that never happened
    assert (w & g).sum() / w.sum() > 0.95  # and few are lost
    empty = np.hypot(*GRID.T) < 60e3  # no boat was ever here; its looks still count
    assert (w & g)[:, empty].sum() / w[:, empty].sum() > 0.95


def test_a_pass_cut_short_claims_nothing_beyond_what_it_saw():
    dets, _ = orbit(0, n_days=360, shift_day=9999)
    day = dets["time_utc"].iloc[0]
    south = dets[(dets["time_utc"] != day) | (dets["y_m"] < 0)]
    p = passes(south, SWATH_MAX)
    cut = p[(p["date"] == day.date()) & (p["hour"] == day.hour)]["footprint"].iat[0]
    assert cut.bounds[3] < 0


def test_too_small_an_area_fails_loudly():
    dets, _ = orbit(0, n_days=360, shift_day=9999)
    near = dets[(dets["x_m"].abs() < 100e3) & (dets["y_m"].abs() < 100e3)]
    with pytest.raises(ValueError, match="wider area"):
        passes(near, SWATH_MAX)


def _two_at_once(seed: int, apart_m: float) -> tuple[pd.DataFrame, list[shapely.Geometry]]:
    """30 days on which two satellites pass in the same hour, apart_m between their tracks: (detections, footprints)."""
    rng = np.random.default_rng(seed)
    sea = box(-500e3, -500e3, 500e3, 500e3)
    strips = [
        rotate(box(x - 125e3, -1e6, x + 125e3, 1e6), 10, (x, 0)).intersection(sea)
        for x in (-apart_m / 2, apart_m / 2)
    ]
    dets = []
    for day in range(0, 360, 12):
        xy = rng.uniform(-500e3, 500e3, (600, 2))
        xy = xy[shapely.contains_xy(shapely.union_all(strips), xy)]
        time = pd.Timestamp("2026-07-01T17:00Z") + pd.Timedelta(days=day)
        dets.append(pd.DataFrame({"x_m": xy[:, 0], "y_m": xy[:, 1], "time_utc": time}))
    return pd.concat(dets, ignore_index=True), strips


@pytest.mark.parametrize("seed", range(5))
def test_two_satellites_in_the_same_hour_leave_the_sea_between_them_unseen(seed):
    dets, strips = _two_at_once(seed, 520e3)  # as over the Netherlands since July 2026 (#641)
    p = passes(dets, SWATH_MAX)
    assert len(p) == 2 * dets["time_utc"].nunique()
    truth = shapely.contains_xy(shapely.union_all(strips), GRID)
    for _, both in p.groupby("date"):
        seen = shapely.contains_xy(shapely.union_all(both["footprint"].to_list()), GRID)
        assert (seen & truth).sum() / seen.sum() > 0.97
        assert (seen & truth).sum() / truth.sum() > 0.9


def test_passes_that_cannot_be_told_apart_fail_loudly():
    dets, _ = _two_at_once(0, 250e3)  # side by side: no empty strip between them, 500 km together
    dets = pd.concat([dets, dets.assign(x_m=dets["x_m"] + 250e3)])
    with pytest.raises(ValueError, match="wider than a swath"):
        passes(dets, SWATH_MAX)

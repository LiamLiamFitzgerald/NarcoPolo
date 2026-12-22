"""Footprints recovered from detections alone, checked against a simulated satellite's known passes (#562)."""

import numpy as np
import pytest
import shapely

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

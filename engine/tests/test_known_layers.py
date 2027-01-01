"""The cargo layers of config.yaml (#671): ships that lie still in their cell, ships under way there and around it."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from core import io
from core.config import load
from core.split import Split
from core.tests.test_schemas import frame
from engine import layers
from engine.looks import _hours, _layer

DAY = date(2026, 3, 2)
MOVING = {"vessel_types": ["cargo"], "moving": True, "around": 1}


def _rows(*rows):
    return pd.DataFrame(rows, columns=["cell_id", "date", "vessel_type", "speed_bin", "hours"])


@pytest.fixture
def sea(roots):
    """A 4 x 3 sea, x 0 to 3 and y 0 to 2."""
    cells = [f"2000_{i}_{j}" for i in range(4) for j in range(3)]
    stage = [frame("reference/cells", cell_id=c, geometry=box(0, 0, 1, 1)) for c in cells]
    io.write_stage("reference/cells", pd.concat(stage), "simulated")
    return cells


def test_moving_hours_are_averaged_over_the_sea_cells_around(sea):
    """9 hours in the middle cell reach all nine cells around it; a corner shares them with 4 sea cells, an edge with 6.
    Hours on land count nowhere."""
    rows = _rows(
        ("2000_1_1", DAY, "cargo", "10-15", 9.0), ("2000_9_9", DAY, "cargo", "10-15", 50.0)
    )
    got = _hours(rows, MOVING).droplevel("date").to_dict()
    want = {
        "2000_1_1": 1.0,
        "2000_0_0": 9 / 4,
        "2000_1_0": 9 / 6,
        "2000_2_1": 1.0,
        "2000_2_2": 9 / 6,
    }
    assert {k: got[k] for k in want} == pytest.approx(want)
    assert "2000_3_1" not in got and len(got) == 9
    assert _hours(rows, {**MOVING, "around": 0}).droplevel("date")["2000_1_1"] == 9


def test_speed_splits_the_ships_and_each_hour_counts_once():
    rows = _rows(("a", DAY, "cargo", "<2", 3.0), ("a", DAY, "cargo", "2-4", 1.0), ("a", DAY, "cargo", ">25", 2.0),
                 ("a", DAY - timedelta(days=9), "cargo", "<2", 1.0), ("a", DAY, "fishing", "<2", 7.0))  # fmt: skip
    still, dates = _layer(rows, {**MOVING, "moving": False}, 2)
    moving, _ = _layer(rows, MOVING, 2)
    assert still["hours"].sum() == 4 and moving["hours"].sum() == 3
    assert dates.min() == DAY - timedelta(
        days=9
    )  # the days cargo has data for, moving that day or not
    assert _layer(rows, ["fishing"], 2)[0]["hours"].sum() == 7
    with pytest.raises(ValueError, match="straddles"):
        _layer(rows, MOVING, 3)
    with pytest.raises(ValueError, match="needs vessel_types"):
        _layer(rows, {"vessel_types": ["cargo"], "around": 1}, 2)


def test_the_real_layers_split_all_cargo_hours_and_explain_ships_that_moved_on():
    """config.yaml's layers. Each ship under way is seen in a cell next to its hourly position: hours of its own cell
    explain next to nothing, the cells around do, and the ships at anchor keep their own weight."""
    known = load()[0]["engine"]["known_layers"]
    assert [k for k, v in known.items() if not v["around"]] == ["stopped_hours", "moving_hours"]
    rng = np.random.default_rng(0)
    side, days = 12, 400
    still = rng.gamma(0.2, 2.0, (days, side, side)) * (rng.random((side, side)) < 0.1)
    moving = rng.poisson(0.05, (days, side, side)).astype(float)
    pad = np.pad(moving, ((0, 0), (1, 1), (1, 1)))
    ring = moving * 0 + sum(
        pad[:, 1 + a : 1 + a + side, 1 + b : 1 + b + side] for a in (-1, 0, 1) for b in (-1, 0, 1)
    )
    y = rng.poisson(0.05 * still + 0.4 * (ring - moving) / 8)
    when = [date(2025, 1, 1) + timedelta(days=k) for k in range(days)]
    ids = [f"2000_{i}_{j}" for i in range(side) for j in range(side)]
    lk = pd.MultiIndex.from_product([when, ids], names=["date", "cell_id"]).to_frame(index=False)
    lk = lk.assign(exposure=1.0, p_detect=1.0, y=y.ravel().astype(float), stopped_hours=still.ravel(),
                   moving_hours=moving.ravel(), moving_around_hours=ring.ravel() / 9)  # fmt: skip
    m = layers.fit(
        lk, pd.Series("r0", index=ids), Split(cutoff=date(2027, 1, 1)), 0.9, 0.5, list(known)
    )
    assert m.beta["stopped_hours"] == pytest.approx(0.05, rel=0.3)
    assert m.beta["moving_around_hours"] == pytest.approx(0.4 * 9 / 8, rel=0.15)
    assert m.beta["moving_hours"] < 0.02

"""The sighting record: boats planted under a simulated satellite come back one by one, with the context they had."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from shapely import contains_xy
from shapely.geometry import box

from core import io
from core.crs import to_wgs84
from core.grid import centroid
from core.schemas import check
from core.split import Split
from core.tests.test_schemas import frame
from engine import layers, sightings
from engine.looks import with_detections
from engine.tests.conftest import open_sea_spots, region_holds_the_cells
from sim.worlds import START, orbit

A, B = "2000_3_4", "2000_4_4"
REGIONS = pd.Series({A: "ra", B: "rb"}, name="region_id")
MODEL = layers.Fit(
    {"ais_hours": 0.1}, pd.DataFrame({"region_id": ["ra", "rb"], "rate": [0.5, 0.2]})
)


@pytest.fixture
def planted(roots):
    """An empty sea around A and B but for: three boats at A and one at B in one pass, one at A in a later pass, one
    before the AIS data starts and one after the cutoff. Returns the two counted pass times."""
    text = io.CONFIG_PATH.read_text()
    io.CONFIG_PATH.write_text(text.replace("radar_source: s1", "radar_source: gfw"))
    region_holds_the_cells()
    dets, truth = orbit(1, n_days=720, shift_day=9999)
    (xa, ya), (xb, yb) = centroid(A), centroid(B)
    dets = dets.assign(x_m=dets["x_m"] + xa, y_m=dets["y_m"] + ya, matched=True, length_m=99.0)
    over = truth[[bool(contains_xy(f, 0, 0)) for f in truth["footprint"]]]
    when = pd.to_datetime(over["date"], utc=True) + pd.to_timedelta(over["hour"], unit="h")
    first, one, two, last = (when.iloc[i] for i in (0, 20, 30, -1))
    boats = pd.DataFrame(
        [(xa, ya, one, True, 12.0), (xa, ya, one, False, np.nan), (xa + 500, ya, one, False, 80.0),
         (xb, yb, one, False, 7.0), (xa, ya, two, True, 30.0), (xa, ya, first, True, 1.0), (xa, ya, last, True, 2.0)],
        columns=["x_m", "y_m", "time_utc", "matched", "length_m"],
    )  # fmt: skip
    dets = pd.concat([dets, boats], ignore_index=True)
    lon, lat = to_wgs84(dets["x_m"].to_numpy(), dets["y_m"].to_numpy())
    raw = dets[["matched", "length_m"]].assign(
        scene_id=None, timestamp=dets["time_utc"], lon=lon, lat=lat
    )
    (roots / "raw").mkdir()
    raw.to_parquet(roots / "raw" / "gfw_sar.parquet")
    cells = [
        frame("reference/cells", cell_id=A, geometry=box(0, 0, 1, 1), lane=True, static_frac=0.0),
        frame("reference/cells", cell_id=B, geometry=box(0, 0, 1, 1), dist_coast_m=9e3, static_frac=0.0),
    ]  # fmt: skip
    io.write_stage("reference/cells", pd.concat(cells), "simulated")
    open_sea_spots(pd.concat(cells))
    days = [first.date() + timedelta(days=1), one.date(), START + timedelta(days=719)]
    ais = pd.DataFrame(
        {"cell_id": A, "date": days, "vessel_type": "cargo", "speed_bin": "<2", "hours": [0.0, 4.0, 0.0]}
    )  # fmt: skip
    io.write_stage("reference/presence_2km", ais, "simulated")
    return one, two, Split(cutoff=last.date())


def test_planted_boats_come_back_with_their_context(planted):
    one, two, split = planted
    looks, dets = with_detections(split)
    mu = layers.expected(MODEL, looks, REGIONS)
    got = check("engine/sightings", sightings.build(dets, looks, REGIONS, mu))
    count = got.groupby(["cell_id", "date"]).size()  # counting the rows gives y back, exactly
    y = looks.set_index(["cell_id", "date"])["y"]
    assert (count.reindex(y.index, fill_value=0) == y).all() and len(got) == y.sum() == 5

    got = got.sort_values(["cell_id", "time_utc", "length_m"], ignore_index=True)
    assert got["cell_id"].tolist() == [A, A, A, A, B]
    assert got["time_utc"].tolist() == [one, one, one, two, one]
    assert got["length_m"].fillna(-1).tolist() == [12, 80, -1, 30, 7]  # unknown stays empty
    assert got["matched"].tolist() == [True, False, False, True, False]
    xa, ya = centroid(A)
    assert got["x_m"].to_numpy()[:4] == pytest.approx([xa, xa + 500, xa, xa], abs=1)
    assert got["y_m"].to_numpy()[:4] == pytest.approx(ya, abs=1)
    assert got["region_id"].tolist() == ["ra"] * 4 + ["rb"]
    assert got["dist_coast_m"].tolist() == [500] * 4 + [9000]
    assert got["lane"].tolist() == [True] * 4 + [False]
    unbuilt = ["anchorage", "port_zone", "exclusion", "static_frac", "inshore_frac", "scene"]
    assert got[unbuilt].isna().all(axis=None)  # no cell has any: unknown, never "no"
    # what GFW's grid spots cover (#649); 4 AIS hours at A on the first day, none later or at B
    share = io.read_stage("reference/gfw_spots").groupby("cell_id")["share"].sum()
    assert got["mu_known"].to_numpy() == pytest.approx([0.4 * share[A]] * 3 + [0, 0])
    assert got["mu_residual"].to_numpy() == pytest.approx([0.5 * share[A]] * 4 + [0.2 * share[B]])


def test_sun_is_up_down_or_unknown_within_the_hour(planted):
    """The same boat at three hours of 21 March 2026 (sunrise in West Cork about 06:40 UTC)."""
    _, _, split = planted
    looks, dets = with_detections(split)
    day = pd.Timestamp("2026-03-21", tz="UTC")
    dets = pd.concat([dets.iloc[[0]]] * 3, ignore_index=True).assign(
        time_utc=[day + pd.Timedelta(hours=h) for h in (4, 6, 9)], date=day.date()
    )
    looks = looks.iloc[[0]].assign(cell_id=dets["cell_id"].iloc[0], date=day.date(), y=3.0)
    got = sightings.build(dets, looks, REGIONS, layers.expected(MODEL, looks, REGIONS))
    assert got["sun_up"].isna().tolist() == [False, True, False]
    assert got["sun_up"].iloc[[0, 2]].tolist() == [False, True]


def test_detections_that_do_not_add_up_fail_loudly(planted):
    looks, dets = with_detections(planted[2])
    mu = layers.expected(MODEL, looks, REGIONS)
    with pytest.raises(ValueError, match="do not add up"):
        sightings.build(dets.iloc[1:], looks, REGIONS, mu)

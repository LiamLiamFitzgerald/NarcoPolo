"""Things that never move: a listed object is explained, boats near it are not, and a spot nobody listed never is."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from shapely import contains_xy
from shapely.geometry import box

from core import io
from core.config import load
from core.crs import to_utm, to_wgs84
from core.grid import FINE, cell_ids
from core.schemas import check
from core.split import Split
from core.tests.test_schemas import frame
from engine import evidence, fixed, layers, looks, sightings
from engine.tests.conftest import open_sea_spots
from sim.worlds import START, listed_object, orbit

SPLIT = Split(cutoff=date(2027, 6, 1))


def _cluster(w, lk):
    """The cluster row of the world's one region, at 5% chance flags."""
    region = pd.Series("sea", index=w.cells["cell_id"], name="region_id")
    model = layers.fit(lk, region, SPLIT, 0.9, prior_rate=0.5)
    mu = layers.expected(model, lk, region)
    out = evidence.table(lk, region, mu, [30.0], [3], 0.1, 199, np.random.default_rng(0), 20)
    return out.set_index("kind").loc["cluster"], mu


def _worlds(extra, where="same"):
    return [
        listed_object(s, side=6, n_days=730, normal=0.05, object_rate=0.6, extra=extra, where=where)
        for s in range(20)
    ]


def test_a_listed_object_is_absorbed_and_an_unlisted_one_is_not():
    """20 seas with nothing but the object: at most 3 flags where 5% are allowed. The same detections without a listing
    are flagged in at least 16: nothing is explained away for looking fixed."""
    listed = unlisted = 0
    for w in _worlds(0.0):
        row, mu = _cluster(w, w.looks)
        listed += row["flag"]
        at = w.looks["cell_id"] == w.truth["object"]
        assert mu.loc[at, "mu_known"].sum() >= w.looks["y_fixed"].sum() * 0.999
        row, _ = _cluster(w, w.looks.drop(columns="y_fixed"))
        unlisted += row["flag"] and w.truth["object"] in row["cells"].split()
    assert listed <= 3
    assert unlisted >= 16


@pytest.mark.parametrize("where", ["same", "next"])
def test_boats_near_a_listed_object_are_still_found(where):
    """As many boats as the object gives detections, in its own cell or the next one: found in at least 16 of 20."""
    found = 0
    for w in _worlds(0.6, where):
        row, _ = _cluster(w, w.looks)
        found += row["flag"] and w.truth["hot"] in row["cells"].split()
    assert found >= 16


OBJECT, VISITOR = (-10.55, 51.22), (-10.45, 51.30)  # lon, lat of the spots as GFW reports them


@pytest.fixture
def sea(roots):
    """A buoy and a boat without AIS that each show up at their own spot every fifth pass; a ship on AIS once passes
    the buoy, and a boat without AIS once stops one spot north of it. Only the buoy is listed."""
    listed = roots / "objects.csv"
    listed.write_text(
        f"name,kind,lat,lon,as_of,source\nTest buoy,buoy,{51.2166},{OBJECT[0]},2025-01-01,test\n"
    )
    text = io.CONFIG_PATH.read_text().replace("radar_source: s1", "radar_source: gfw")
    io.CONFIG_PATH.write_text(text.replace("reference/fixed_objects.csv", str(listed)))
    x, y = (v.tolist() for v in to_utm(*(np.array([OBJECT, VISITOR]).T)))
    dets, truth = orbit(1, n_days=720, shift_day=9999)
    lon, lat = to_wgs84(dets["x_m"].to_numpy() + x[0], dets["y_m"].to_numpy() + y[0])
    over = truth[
        [
            bool(contains_xy(f, 0, 0) & contains_xy(f, x[1] - x[0], y[1] - y[0]))
            for f in truth["footprint"]
        ]
    ]
    when = pd.to_datetime(over["date"], utc=True) + pd.to_timedelta(over["hour"], unit="h")
    rows = [(t, *spot, False) for t in when.iloc[2::5] for spot in (OBJECT, VISITOR)]
    rows += [(when.iloc[3], *OBJECT, True), (when.iloc[4], OBJECT[0], OBJECT[1] + 0.01, False)]
    planted = pd.DataFrame(rows, columns=["timestamp", "lon", "lat", "matched"])
    around = pd.DataFrame({"timestamp": dets["time_utc"], "lon": lon, "lat": lat, "matched": True})
    raw = pd.concat([around, planted], ignore_index=True).assign(length_m=np.nan, scene_id=None)
    (roots / "raw").mkdir()
    raw.to_parquet(roots / "raw" / "gfw_sar.parquet")
    x_all, y_all = to_utm(planted["lon"].to_numpy(), planted["lat"].to_numpy())
    ids = sorted(set(cell_ids(x_all, y_all, FINE)))
    cells = [frame("reference/cells", cell_id=c, geometry=box(0, 0, 1, 1)) for c in ids]
    io.write_stage("reference/cells", pd.concat(cells), "simulated")
    open_sea_spots(pd.concat(cells))
    days = [START + timedelta(days=d) for d in range(720)]
    ais = pd.DataFrame(
        {"cell_id": ids[0], "date": days, "vessel_type": "cargo", "speed_bin": "<2", "hours": 1.0}
    )
    io.write_stage("reference/presence_2km", ais, "simulated")
    lk, found = looks.with_detections(Split(cutoff=START + timedelta(days=720)))
    region = pd.Series("sea", index=ids, name="region_id")
    model = layers.fit(lk, region, SPLIT, 0.9, prior_rate=0.5)
    seen = sightings.build(found, lk, region, layers.expected(model, lk, region))
    return check("engine/looks", lk), check("engine/sightings", seen), len(when.iloc[2::5])


def test_only_the_listed_spot_is_counted_as_an_object(sea):
    lk, seen, visits = sea
    assert lk["y"].sum() == 2 * visits + 2  # every detection is kept
    assert (
        lk["y_fixed"].sum() == visits
    )  # not the ship on AIS, the boat one spot north, or the visitor
    assert seen["object"].dropna().unique().tolist() == ["Test buoy"]
    assert seen["object"].notna().sum() == visits + 1  # the ship was at the buoy too


def test_an_unlisted_visitor_is_a_suspect_and_stays_unexplained(sea):
    lk, seen, visits = sea
    got = check("engine/suspects", fixed.suspects(seen, lk, 0.01, min_days=visits))
    assert got[["lon", "lat", "days"]].to_numpy().tolist() == [[*VISITOR, visits]]
    assert got["looked_days"].iloc[0] > visits
    assert fixed.suspects(seen, lk, 0.01, min_days=visits + 1).empty
    mine = seen[seen["cell_id"] == got["cell_id"].iloc[0]]
    buoy = seen[seen["object"].notna()]
    assert mine["mu_known"].max() < 0.1 * buoy["mu_known"].max()


def test_undecided_days_and_unknown_matches_fail_loudly(sea):
    lk, seen, _ = sea
    with pytest.raises(ValueError, match="suspect_min_days"):
        fixed.run()
    with pytest.raises(ValueError, match="match AIS"):
        fixed.suspects(seen.assign(matched=pd.NA), lk, 0.01, min_days=3)


def test_every_listed_object_has_a_public_source():
    cfg = load(io.CONFIG_PATH)[0]
    rows = pd.read_csv(io.ROOT / cfg["engine"]["fixed"]["objects"])
    assert rows["source"].str.startswith("https://").all()
    assert fixed.names_at(rows["lon"], rows["lat"], cfg).tolist() == rows["name"].tolist()
    assert fixed.names_at([-10.55], [51.23], cfg).tolist() == [None]  # one spot north of M3


def test_a_row_without_a_source_fails_loudly(roots):
    bad = roots / "objects.csv"
    bad.write_text("name,kind,lat,lon,as_of,source\nRock,rock,51.2,-10.5,2025-01-01,\n")
    text = io.CONFIG_PATH.read_text()
    io.CONFIG_PATH.write_text(text.replace("reference/fixed_objects.csv", str(bad)))
    with pytest.raises(ValueError, match="every column"):
        fixed.names_at([-10.5], [51.2], load(io.CONFIG_PATH)[0])


def test_scrambled_seas_hold_no_listed_object():
    from validate.noise import noise_test

    w = _worlds(0.0)[0]
    cfg = load(io.CONFIG_PATH)[0]
    small = {
        "n_regions": 2,
        "false_alarms_per_region_year": 0.2,
        "null_shuffles": 99,
        "null_finer": 1,
    }
    out = noise_test(w.looks, SPLIT, {**cfg, "engine": {**cfg["engine"], **small}}, "days", 1, 0)
    assert set(out["kind"]) == {"burst", "spell", "recurrence"}

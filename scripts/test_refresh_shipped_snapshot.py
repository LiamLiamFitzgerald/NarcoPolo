"""scripts/refresh_shipped_snapshot.py on a small hand-made snapshot (#441)."""

import json

import pytest
from shapely.geometry import box, mapping

from core.crs import to_wgs84
from patrol import KN_MS, SHIP_KN
from scripts import refresh_shipped_snapshot as rs


def _ll(x, y):
    lon, lat = to_wgs84(x, y)
    return {"lon": float(lon), "lat": float(lat)}


def _snap():
    # a wall of land from x 503 to 505 km, open only north of y 5 712 km; base west of it, the site east
    (x0, y0), (x1, y1) = (_ll(503_000, 5_690_000).values(), _ll(505_000, 5_712_000).values())
    land = box(x0, y0, x1, y1)
    region = {"lon_min": _ll(495_000, 5_690_000)["lon"], "lat_min": _ll(495_000, 5_690_000)["lat"],
              "lon_max": _ll(515_000, 5_718_000)["lon"], "lat_max": _ll(515_000, 5_718_000)["lat"]}  # fmt: skip
    drop = "59 radar vessels with no AIS appeared ... against 5.9 expected."
    return {
        "meta": {"region": region},
        "basemap": {"features": [{"properties": {"kind": "land"}, "geometry": mapping(land)}]},
        "cells": {"legends": {"unusual": {"breaks": [0.0, 1.0]}}},
        "piers": [{"id": "p", "name": "Harbour", **_ll(500_000, 5_700_000)}],
        "sites": [{"id": "s", "lens": "dropoff", "reasons": [drop], **_ll(509_000, 5_700_000)}],
        "plan": {"ship": [{"id": "base", **_ll(500_000, 5_700_000)}], "aircraft": []},
    }


def test_upgrade_adds_places_and_sea_hours_that_go_round_the_land(tmp_path):
    p = tmp_path / "snapshot.json"
    p.write_text(json.dumps(_snap()))
    rs.main([str(p)])
    snap = json.loads(p.read_text())
    pl = snap["meta"]["planner"]
    assert pl["keys"] == ["base", "pier:p", "dropoff:s"]
    i, j = pl["keys"].index("base"), pl["keys"].index("dropoff:s")
    straight = 9_000 / (SHIP_KN * KN_MS * 3600)
    # round the north end of the wall: at least 12 km up and 12 km down, never the 9 km straight line
    assert pl["hours"]["ship"][i][j] > 3 * straight
    assert pl["hours"]["aircraft"][i][j] < pl["hours"]["ship"][i][j]
    s = snap["sites"][0]
    assert s["place"] == "9 km E of Harbour" and s["kind"] == "dropoff"
    assert s["coast_km"] == pytest.approx(4.0, abs=0.05)


def test_upgrade_refuses_a_snapshot_without_land():
    snap = _snap()
    snap["basemap"]["features"] = []
    with pytest.raises(ValueError, match="no land"):
        rs.upgrade(snap)

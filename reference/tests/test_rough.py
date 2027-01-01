"""The rough area builder (#641) on a made-up coast, in West Cork's projection and in another one."""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from core import io
from core.config import load
from reference import rough


def _raw(root, b, monkeypatch):
    """raw/ with land north of the box's middle (one polygon of two arcs, the second stored backwards) and one ship
    hour every day in the middle of its southern half, plus a ship far away. Returns that middle."""
    west, east, north = b["lon_min"] - 3, b["lon_max"] + 3, b["lat_max"] + 3
    middle = (b["lat_min"] + b["lat_max"]) / 2
    corners = np.array([[west, middle], [east, middle], [east, north], [west, north]])
    k = 1e-4
    steps = np.round((corners - corners[0]) / k).astype(int)
    there, back = steps[[0, 1, 2]], steps[[0, 3, 2]]
    arcs = [np.diff(a, axis=0, prepend=[[0, 0]]).tolist() for a in (there, back)]
    transform = {"scale": [k, k], "translate": corners[0].tolist()}
    shapes = {"land": {"geometries": [{"type": "MultiPolygon", "arcs": [[[0, ~1]]]}]}}
    root.mkdir()
    (root / "land-10m.json").write_text(
        json.dumps({"transform": transform, "arcs": arcs, "objects": shapes})
    )
    at = (
        round((b["lon_min"] + b["lon_max"]) / 2, 2),
        round((b["lat_min"] + middle) / 2, 2),
    )
    day = pd.Timestamp("2026-08-01").date()
    spots = [at, (at[0] + 0.01, at[1] + 0.01), (at[0] + 9, at[1])]
    rows = [(*s, day, "<2", "cargo", 1.0) for s in spots]
    cols = ["lon", "lat", "date", "speed_bin", "vessel_type", "hours"]
    pd.DataFrame(rows, columns=cols).to_parquet(root / "gfw_presence.parquet")
    monkeypatch.setenv("NARCO_RAW", str(root))
    return middle


def test_builds_the_sea_and_the_ships_inside_the_box(tmp_path, monkeypatch):
    monkeypatch.setenv("NARCO_DATA", str(tmp_path / "data"))
    b = load(io.CONFIG_PATH)[0]["region_bbox"]
    middle = _raw(tmp_path / "raw", b, monkeypatch)
    cells, presence, _ = rough.build()
    height = (middle - b["lat_min"]) * 111.2e3  # metres per degree of latitude
    width = (
        (b["lon_max"] - b["lon_min"]) * 111.3e3 * np.cos(np.radians((b["lat_min"] + middle) / 2))
    )
    assert cells["sea_frac"].sum() * 4e6 == pytest.approx(height * width, rel=0.02)
    assert cells["dist_coast_m"].max() == pytest.approx(height, rel=0.05)
    assert presence["hours"].sum() == pytest.approx(2)  # the far ship is not in it
    io.write_stage("reference/cells", cells, "real")  # and both fit the schemas
    io.write_stage("reference/presence_2km", presence, "real")


def test_land_outside_the_view_is_an_error(tmp_path, monkeypatch):
    _raw(tmp_path / "raw", load(io.CONFIG_PATH)[0]["region_bbox"], monkeypatch)
    with pytest.raises(ValueError, match="no land"):
        rough.land(tmp_path / "raw" / "land-10m.json", box(60, 0, 61, 1))


def test_another_area_is_stored_in_its_own_projection(tmp_path, monkeypatch):
    """A fresh process, because the projection is fixed once per run."""
    b = load(io.CONFIG_PATH)[0]["areas"]["holland"]
    _raw(tmp_path / "raw", b, monkeypatch)
    env = {**os.environ, "NARCO_DATA": str(tmp_path / "data"), "NARCO_AREA": "holland"}
    subprocess.run([sys.executable, "-m", "reference.rough"], cwd=io.ROOT, env=env, check=True)
    show = (
        "from core import io; from core.crs import to_wgs84; c = io.read_stage('reference/cells');"
        "print(c.crs.to_epsg(), *to_wgs84(*c.geometry.union_all().centroid.coords[0]))"
    )
    run = subprocess.run(
        [sys.executable, "-c", show],
        cwd=io.ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    epsg, lon, lat = map(float, run.stdout.split())
    assert epsg == 32631
    assert b["lon_min"] < lon < b["lon_max"] and b["lat_min"] < lat < b["lat_max"]

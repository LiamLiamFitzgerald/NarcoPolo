"""reference._real's raw readers (#434), fast: _piers and _inshore on the simulator's raw/ files, known answer =
what the simulator planted. The whole real path is reference/tests/test_real.py (slow)."""

import shutil

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from core import io
from core.config import load
from reference import _real
from sim.simulate import simulate


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    raw = tmp_path_factory.mktemp("raw")
    mp.setenv("NARCO_DATA", str(tmp_path_factory.mktemp("data")))
    mp.setenv("NARCO_RAW", str(raw))
    simulate(load(io.CONFIG_PATH)[0], 20261127)
    cells = io.read_stage("reference/cells")
    piers = io.read_stage("reference/piers")
    mp.undo()
    fine = gpd.GeoDataFrame(cells[cells["level"] == 2000], crs=32629).reset_index(drop=True)
    return raw, fine, piers


def _layers(monkeypatch, keys: list[str]) -> None:
    """config ingest.inshore_layers with these keys (the values are ingest's download sources, unused here)."""
    cfg = {"ingest": {"inshore_layers": {k: {} for k in keys}}}
    monkeypatch.setattr(_real, "load", lambda _p: (cfg, ""))


def test_piers_keep_the_planted_road_access(sim):
    raw, _, planted = sim
    p = _real._piers(raw)
    assert list(p["road_access"]) == list(planted["road_access"])
    assert p["road_access"].any() and not p["road_access"].all()  # both answers present


def test_inshore_recovers_the_planted_fraction(sim, monkeypatch):
    raw, fine, _ = sim
    _layers(
        monkeypatch, []
    )  # nothing configured: ingest's stub / the simulator's inshore_grounds.gpkg
    got = _real._inshore(raw, fine)
    assert np.allclose(got, fine["inshore_frac"], equal_nan=True)
    assert got.notna().any() and (got > 0).any()


def test_inshore_reads_every_configured_layer_by_its_key(sim, monkeypatch, tmp_path):
    """#434: ingest writes raw/inshore/<config key>.gpkg; the grounds split over two keyed files give the same answer."""
    raw, fine, _ = sim
    band = gpd.read_file(raw / "inshore" / "inshore_grounds.gpkg").to_crs(32629)
    x0, y0, x1, y1 = band.total_bounds
    mid = (x0 + x1) / 2
    (tmp_path / "inshore").mkdir()
    for key, half in (("net", box(x0, y0, mid, y1)), ("pot", box(mid, y0, x1, y1))):
        band.clip(half).to_file(tmp_path / "inshore" / f"{key}.gpkg", layer=key)
    shutil.copy(raw / "inshore" / "survey_extent.gpkg", tmp_path / "inshore")
    _layers(monkeypatch, ["net", "pot"])
    got = _real._inshore(tmp_path, fine)
    assert np.allclose(got, fine["inshore_frac"], equal_nan=True)


def test_inshore_with_a_configured_layer_missing_is_unknown_not_zero(sim, monkeypatch):
    raw, fine, _ = sim
    _layers(monkeypatch, ["net"])  # configured, but raw/inshore/net.gpkg was never downloaded
    assert _real._inshore(raw, fine).isna().all()

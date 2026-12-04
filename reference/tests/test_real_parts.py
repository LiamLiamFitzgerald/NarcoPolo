"""reference._real's file readers on small hand-made raw/ folders (#434): fast, unlike the slow end-to-end test_real."""

import geopandas as gpd
import numpy as np
from shapely.geometry import Point, box

from core.grid import FINE, _origin
from reference import _real


def _cells() -> gpd.GeoDataFrame:
    x0, y0 = _origin()
    return gpd.GeoDataFrame(
        {"cell_id": ["2000_0_0", "2000_1_0", "2000_2_0"]},
        geometry=[box(x0 + i * FINE, y0, x0 + (i + 1) * FINE, y0 + FINE) for i in range(3)],
        crs=32629,
    )


def _write(path, geom) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(geometry=[geom], crs=32629).to_file(path, driver="GPKG")


def test_inshore_merges_every_layer_ingest_wrote_inside_the_survey(tmp_path):
    """ingest names each layer after its config key, not inshore_grounds: all of them count.
    Known answer: cell 0 half covered by "pots", cell 1 a quarter by "nets", cell 2 outside the survey."""
    x0, y0 = _origin()
    _write(tmp_path / "inshore" / "pots.gpkg", box(x0, y0, x0 + FINE / 2, y0 + FINE))
    _write(tmp_path / "inshore" / "nets.gpkg", box(x0 + FINE, y0, x0 + 1.25 * FINE, y0 + FINE))
    _write(tmp_path / "inshore" / "survey_extent.gpkg", box(x0, y0, x0 + 2 * FINE, y0 + FINE))
    out = _real._inshore(tmp_path, _cells())
    assert np.allclose(out.to_numpy()[:2], [0.5, 0.25])
    assert np.isnan(out.iloc[2])  # unsurveyed: NaN, not 0


def test_inshore_reads_every_layer_inside_one_geopackage(tmp_path):
    """ingest writes a multi-layer source into one .gpkg (#434): the second layer must count too.
    Known answer: one file, layer "pots" covers half of cell 0, layer "nets" a quarter of cell 1."""
    x0, y0 = _origin()
    path = tmp_path / "inshore" / "grounds.gpkg"
    path.parent.mkdir(parents=True)
    for layer, geom in [
        ("pots", box(x0, y0, x0 + FINE / 2, y0 + FINE)),
        ("nets", box(x0 + FINE, y0, x0 + 1.25 * FINE, y0 + FINE)),
    ]:
        gpd.GeoDataFrame(geometry=[geom], crs=32629).to_file(path, layer=layer, driver="GPKG")
    _write(tmp_path / "inshore" / "survey_extent.gpkg", box(x0, y0, x0 + 2 * FINE, y0 + FINE))
    out = _real._inshore(tmp_path, _cells())
    assert np.allclose(out.to_numpy()[:2], [0.5, 0.25])


def test_inshore_without_maps_is_unknown_not_zero(tmp_path):
    x0, y0 = _origin()
    assert _real._inshore(tmp_path, _cells()).isna().all()  # no folder
    _write(tmp_path / "inshore" / "survey_extent.gpkg", box(x0, y0, x0 + 3 * FINE, y0 + FINE))
    assert _real._inshore(tmp_path, _cells()).isna().all()  # an extent but no fishing layer
    (tmp_path / "inshore" / "survey_extent.gpkg").unlink()
    _write(tmp_path / "inshore" / "pots.gpkg", box(x0, y0, x0 + FINE, y0 + FINE))
    assert _real._inshore(tmp_path, _cells()).isna().all()  # a layer but no extent


def test_piers_reads_lon_lat_osm_and_never_assumes_a_road(tmp_path):
    """A file without ingest's road_access column: tagged rows only, in UTM metres, and no road access."""
    gpd.GeoDataFrame(
        {"man_made": ["pier", "lighthouse"], "leisure": [None, None], "name": ["a", "b"]},
        geometry=[Point(-8.5, 51.6), Point(-8.4, 51.6)],
        crs=4326,
    ).to_file(tmp_path / "osm_piers.geojson", driver="GeoJSON")
    p = _real._piers(tmp_path)
    assert list(p["name"]) == ["a"] and not p["road_access"].any()
    assert p.crs is not None and p.crs.to_epsg() == 32629 and p.geometry.x.min() > 100_000

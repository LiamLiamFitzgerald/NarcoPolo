"""coverage (#37) against the simulator's own raw files: raw/s1/*.json footprints and raw/era5.nc."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

import coverage as cv
from core import io
from core.config import load
from core.grid import FINE, _origin
from core.schemas import check
from sim.simulate import simulate


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    raw = tmp_path_factory.mktemp("raw")
    mp.setenv("NARCO_DATA", str(tmp_path_factory.mktemp("data")))
    mp.setenv("NARCO_RAW", str(raw))
    simulate(load(io.CONFIG_PATH)[0], 20261127)
    cells = gpd.GeoDataFrame(io.read_stage("reference/cells"), crs=32629)
    truth = io.read_stage("coverage/exposure")
    era5 = cv._read_era5(raw / "era5.nc")
    passes = cv._read_passes(raw / "s1")
    _PLANTED["coverage/weather_daily"] = io.read_stage("coverage/weather_daily")
    mp.undo()
    return cells, truth, era5, passes


_PLANTED: dict[
    str, pd.DataFrame
] = {}  # other stage files the sim fixture planted, for the tests that need them


def test_reads_every_scene_pass(sim):
    _, truth, _, passes = sim
    assert len(passes) > 20 and passes["downloaded"].all()
    assert set(passes["pass_id"]) <= set(truth["pass_id"])


def test_recovers_the_simulated_weather_and_coverage(sim):
    cells, truth, era5, passes = sim
    out = cv.build_exposure(passes, cells, era5)
    check("coverage/exposure", out)
    m = out.merge(truth, on=["cell_id", "pass_id"], suffixes=("", "_sim"))
    fine = cells[cells["level"] == 2000].set_index("cell_id")["sea_frac"]
    assert len(m) == len(out)
    assert np.allclose(m["wind_ms"], m["wind_ms_sim"], atol=1e-4)  # ERA5 stored as float32
    assert np.allclose(
        m["hs_m"], m["hs_m_sim"], atol=1e-4
    )  # shore cells take the nearest wave point (A8)
    # the simulator's covered_frac ignores land; the spec's counts only sea: they differ by sea_frac
    # (footprints are stored to 0.1 m in the scene JSON, so edge cells differ by ~1e-5)
    assert np.allclose(m["covered_frac"], m["covered_frac_sim"] * m["cell_id"].map(fine), atol=1e-4)


def test_a_known_pass_covers_its_footprint_area_within_2_percent(sim):
    cells, _, _, passes = sim
    fine = cells[cells["level"] == 2000]
    p = passes.iloc[0]
    cov = cv.covered_frac(p.footprint, fine)
    sea = fine.geometry.union_all()  # the simulator's cells span exactly its sea band
    shore = fine[fine["sea_frac"] < 1]  # the shore row is only part sea, along its southern side
    top = shore.geometry.bounds["miny"].min() + shore["sea_frac"].iloc[0] * FINE
    sea = sea.intersection(box(*sea.bounds[:3], top))
    want = p.footprint.intersection(sea).area
    assert (cov * fine.area).sum() == pytest.approx(want, rel=0.02)


def test_a_rough_pass_gives_zero_small_boat_exposure_everywhere(sim):
    cells, _, era5, passes = sim
    out = cv.build_exposure(passes, cells, era5)
    rough = out.groupby("pass_id")["wind_ms"].min() >= 6
    assert rough.any(), "the simulator should have at least one rough pass"
    assert (out[out["pass_id"].isin(rough[rough].index)]["exposure_small"] == 0).all()
    calm = out[out["calm"]]
    assert (calm["exposure_small"] == calm["covered_frac"]).all()


def test_a_pass_not_downloaded_is_unobserved_even_when_calm(sim):
    cells, _, era5, passes = sim
    p = passes.copy()
    p["downloaded"] = False
    out = cv.build_exposure(p, cells, era5)
    assert out["calm"].any() and (out["exposure_small"] == 0).all()


def test_post_storm_needs_24_stormy_hours_in_the_last_72():
    cells = gpd.GeoDataFrame(
        geometry=[box(*_origin(), _origin()[0] + FINE, _origin()[1] + FINE)], crs=32629
    )
    t = np.datetime64("2026-08-01T00:00", "ns") + np.arange(100) * np.timedelta64(1, "h")
    from core.crs import to_wgs84

    c = cells.centroid
    lon, lat = to_wgs84(c.x.iloc[0], c.y.iloc[0])
    swh = np.full((100, 1, 1), 1.0)
    era5 = {
        "time": t,
        "lat": np.array([float(lat)]),
        "lon": np.array([float(lon)]),
        "u10": np.zeros((100, 1, 1)),
        "v10": np.zeros((100, 1, 1)),
        "swh": swh,
    }
    when = pd.Timestamp("2026-08-04T04:00", tz="UTC")  # hour 76
    swh[20:43] = 3.0  # 23 stormy hours inside the window
    assert not cv.post_storm(era5, cells, when).iloc[0]
    swh[43] = 3.0  # 24
    assert cv.post_storm(era5, cells, when).iloc[0]
    swh[:] = 1.0
    swh[0:30] = (
        3.0  # 30 stormy hours, but a pass at hour 99 looks back over hours 27-98: only 3 of them
    )
    assert not cv.post_storm(era5, cells, pd.Timestamp("2026-08-05T03:00", tz="UTC")).iloc[0]


def test_weather_daily_recovers_the_simulated_daily_weather(sim):
    """#208 known answer: from the simulator's raw/era5.nc, every 2 km cell-day equals the weather_daily it planted."""
    cells, _, era5, _ = sim
    planted = _PLANTED["coverage/weather_daily"]
    out = check("coverage/weather_daily", cv._weather_daily(era5, cells))
    key = ["cell_id", "date"]
    m = planted.assign(date=pd.to_datetime(planted["date"])).merge(
        out, on=key, suffixes=("_p", "_b")
    )
    assert len(m) == len(planted) == len(out)
    assert np.allclose(m["wind_max_ms_p"], m["wind_max_ms_b"], atol=1e-4)
    assert np.allclose(m["hs_max_m_p"], m["hs_max_m_b"], atol=1e-4)


def _one_cell_era5(hours: int) -> tuple[gpd.GeoDataFrame, dict[str, np.ndarray]]:
    from core.crs import to_wgs84

    cells = gpd.GeoDataFrame(
        {"cell_id": ["2000_0_0"], "level": [2000]},
        geometry=[box(*_origin(), _origin()[0] + FINE, _origin()[1] + FINE)],
        crs=32629,
    )
    c = cells.centroid
    lon, lat = to_wgs84(c.x.iloc[0], c.y.iloc[0])
    t = np.datetime64("2026-08-01T00:00", "ns") + np.arange(hours) * np.timedelta64(1, "h")
    era5 = {
        "time": t,
        "lat": np.array([float(lat)]),
        "lon": np.array([float(lon)]),
        "u10": np.zeros((hours, 1, 1)),
        "v10": np.zeros((hours, 1, 1)),
        "swh": np.ones((hours, 1, 1)),
    }
    return cells, era5


def test_weather_daily_is_the_max_over_each_utc_day_and_unknown_has_no_row():
    cells, era5 = _one_cell_era5(60)  # 1 Aug, 2 Aug, and 12 hours of 3 Aug
    era5["u10"][5], era5["v10"][5] = 3.0, 4.0  # wind 5 m/s at 05:00 on 1 Aug
    era5["swh"][30] = 2.5  # waves 2.5 m at 06:00 on 2 Aug
    era5["u10"][48:] = np.nan  # 3 Aug: wind unknown all day
    out = check("coverage/weather_daily", cv._weather_daily(era5, cells))
    by_day = out.set_index(pd.to_datetime(out["date"]).dt.strftime("%m-%d"))
    assert list(by_day.index) == ["08-01", "08-02"]  # 3 Aug unknown: no row, never 0
    assert by_day.loc["08-01", "wind_max_ms"] == pytest.approx(5.0)
    assert by_day.loc["08-01", "hs_max_m"] == pytest.approx(1.0)
    assert by_day.loc["08-02", "wind_max_ms"] == pytest.approx(0.0)
    assert by_day.loc["08-02", "hs_max_m"] == pytest.approx(2.5)


def test_weather_daily_without_era5_is_empty_not_zero():
    cells, _ = _one_cell_era5(1)
    out = check("coverage/weather_daily", cv._weather_daily(None, cells))
    assert out.empty and list(out.columns) == ["cell_id", "date", "wind_max_ms", "hs_max_m"]


def _fine_cells() -> gpd.GeoDataFrame:
    x0, y0 = _origin()
    return gpd.GeoDataFrame(
        {"cell_id": ["2000_0_0", "2000_1_0"], "level": [2000, 2000], "sea_frac": [1.0, 1.0]},
        geometry=[box(x0 + i * FINE, y0, x0 + (i + 1) * FINE, y0 + FINE) for i in range(2)],
        crs=32629,
    )


def test_no_pass_at_all_gives_an_empty_exposure_not_a_crash(tmp_path, caplog):
    """#434: an empty raw/s1 (e.g. ingest had no ERA5 to pick passes with) writes no rows, and says so."""
    passes = cv._read_passes(tmp_path / "s1")
    with caplog.at_level("WARNING", logger="coverage"):
        out = check("coverage/exposure", cv.build_exposure(passes, _fine_cells(), None))
    assert out.empty
    assert "no Sentinel-1 passes" in caplog.text


def test_a_listed_pass_never_downloaded_is_observed_with_zero_exposure(tmp_path):
    """#434: raw/s1_passes.json lists passes ingest did not download (no scene JSON); they get rows with exposure 0.
    Known answer: the footprint covers cell 0 whole and cell 1 not at all."""
    import json

    from core.crs import to_wgs84

    x0, y0 = _origin()
    lon, lat = to_wgs84([x0 + 10, x0 + FINE - 10], [y0 + 10, y0 + FINE - 10])
    # a little past cell 0's west and south edges
    wkt = box(min(lon) - 0.01, min(lat) - 0.01, max(lon), max(lat)).wkt
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1_passes.json").write_text(
        json.dumps(
            [
                {
                    "pass_id": "S1A_000001",
                    "time": "2025-08-01T06:30:00+00:00",
                    "footprint": wkt,
                    "downloaded": False,
                }
            ]
        )
    )
    passes = cv._read_passes(tmp_path / "s1")
    assert list(passes["pass_id"]) == ["S1A_000001"] and not passes["downloaded"].any()
    out = cv.build_exposure(passes, _fine_cells(), None)  # unknown weather: not calm
    assert out["covered_frac"].to_numpy() == pytest.approx([1.0, 0.0], abs=0.02)
    assert (out["exposure_small"] == 0).all()

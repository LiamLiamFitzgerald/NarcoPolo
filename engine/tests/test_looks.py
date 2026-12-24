"""The looks table: known answers on hand-made stage files, then one simulated season."""

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from shapely import contains_xy
from shapely.geometry import box

from core import io
from core.config import load
from core.crs import to_wgs84
from core.detect_prob import mean_p
from core.grid import centroid
from core.schemas import check
from core.split import Split
from core.tests.test_schemas import frame
from engine.looks import build, views, with_detections
from engine.tests.conftest import CURVE, open_sea_spots, region_holds_the_cells
from sim.worlds import START, orbit

DAY = date(2026, 11, 10)
SPLIT = Split(cutoff=date(2026, 11, 20))


def _p(wind):
    return 1 / (1 + np.exp(-1 + 0.5 * wind))


def _pass(cell, pid, day, exposure, wind, calm=True):
    t = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=6)
    return {
        "cell_id": cell, "pass_id": pid, "time_utc": t, "covered_frac": 1.0, "wind_ms": wind, "hs_m": 0.5,
        "calm": calm, "exposure_small": exposure, "post_storm": False,
    }  # fmt: skip


def _det(i, pid, cell, day, p_boat, size="small", ghost=False):
    x, y = centroid(cell)
    return {
        "det_id": f"d{i}", "pass_id": pid, "time_utc": pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=6),
        "x_m": x, "y_m": y, "peak_ratio_vv_db": 9.0, "peak_ratio_vh_db": 6.0, "pol_agree": True,
        "n_px": 3, "size_class": size, "ghost": ghost, "p_boat": p_boat,
    }  # fmt: skip


A, B = "2000_3_4", "2000_4_4"


@pytest.fixture
def stages(roots):
    """A: two calm passes on DAY and a later one after the cutoff. B: one calm pass, one rough."""
    region_holds_the_cells()
    late = SPLIT.cutoff + timedelta(days=1)
    rough = DAY + timedelta(days=2)
    exposure = [
        _pass(A, "s1", DAY, 0.8, 2.0),
        _pass(A, "s2", DAY, 0.4, 5.0),
        _pass(B, "s1", DAY, 1.0, 2.0),
        _pass(B, "s3", rough, 0.0, 9.0, calm=False),
        _pass(A, "s4", late, 1.0, 2.0),
    ]
    dets = [
        _det(1, "s1", A, DAY, 0.7),
        _det(2, "s2", A, DAY, 1.0, size="large"),  # a cargo ship: the known layer has to see it
        _det(3, "s1", A, DAY, 0.9, ghost=True),  # a radar ghost is never a boat
        _det(4, "s3", B, rough, 0.8),  # seen on a rough pass, which is not a look
        _det(5, "s4", A, late, 0.8),
    ]
    presence = pd.DataFrame(
        [(A, DAY, "cargo", "<2", 1.5), (A, DAY, "carrier", "2-4", 0.5), (A, DAY, "fishing", "<2", 9.0),
         (A, SPLIT.cutoff, "cargo", "<2", 3.0), (B, DAY - timedelta(days=5), "cargo", "<2", 3.0)],
        columns=["cell_id", "date", "vessel_type", "speed_bin", "hours"],
    )  # fmt: skip
    cells = pd.concat(
        [frame("reference/cells", cell_id=c, geometry=box(0, 0, 1, 1)) for c in (A, B)]
    )
    io.write_stage("reference/cells", cells, "simulated")
    io.write_stage("coverage/exposure", pd.DataFrame(exposure), "simulated")
    io.write_stage("detect/detections", pd.DataFrame(dets), "simulated")
    io.write_stage("reference/presence_2km", presence, "simulated")
    return roots


def test_known_answer_on_hand_made_stages(stages):
    looks = check("engine/looks", build(SPLIT)).set_index("cell_id")
    assert list(looks.index) == [A, B] and set(looks["date"]) == {DAY}  # no rough and no late look
    a, b = looks.loc[A].to_dict(), looks.loc[B].to_dict()
    assert a["exposure"] == pytest.approx(1.2)  # two passes that day
    assert a["exposure"] * a["p_detect"] == pytest.approx(0.8 * _p(2) + 0.4 * _p(5))
    assert a["y"] == pytest.approx(1.7)  # the small boat and the large ship, not the ghost
    assert a["ais_hours"] == pytest.approx(2.0)  # cargo and carrier, not fishing
    assert b["y"] == 0 and b["ais_hours"] == 0  # looked, nothing there


def _add_fishing_layer():
    text = io.CONFIG_PATH.read_text()
    old = "    ais_hours: [cargo, carrier]"
    assert old in text
    io.CONFIG_PATH.write_text(text.replace(old, "    fishing_hours: [fishing]\n" + old))


def test_each_known_layer_gets_its_own_column(stages):
    """Fishing as a second layer in config (#584): one more column, zero where a look saw none."""
    _add_fishing_layer()
    looks = check("engine/looks", build(SPLIT)).set_index("cell_id")
    assert looks["fishing_hours"].to_dict() == {A: 9.0, B: 0.0}  # looked that day, no fishing at B
    assert looks["ais_hours"].to_dict() == {A: pytest.approx(2.0), B: 0.0}


def test_days_only_one_layer_has_data_for_are_dropped(stages, caplog):
    _add_fishing_layer()
    presence = io.read_stage("reference/presence_2km")
    fishing = presence["vessel_type"] == "fishing"
    late = presence["date"].mask(fishing, pd.Timestamp(SPLIT.cutoff))
    presence = presence.assign(date=late)  # cargo covers DAY, fishing does not
    io.write_stage("reference/presence_2km", presence, "simulated")
    with pytest.raises(ValueError, match="no usable radar pass"):
        build(SPLIT)
    assert "fall outside the AIS data" in caplog.text


def test_a_known_layer_without_any_data_fails_loudly(stages):
    _add_fishing_layer()
    presence = io.read_stage("reference/presence_2km")
    io.write_stage(
        "reference/presence_2km", presence[presence["vessel_type"] != "fishing"], "simulated"
    )
    with pytest.raises(ValueError, match="fishing_hours"):
        build(SPLIT)


def test_the_detections_behind_y_come_back_one_by_one(stages):
    """Our own scenes give no length and no AIS match, so those stay empty (#604)."""
    looks, dets = with_detections(SPLIT)
    assert looks.equals(build(SPLIT))
    assert sorted(dets["weight"]) == [0.7, 1.0]  # not the ghost, the rough pass or the late one
    assert set(dets["scene"]) == {"s1", "s2"} and set(dets["cell_id"]) == {A}
    assert dets[["length_m", "matched"]].isna().all(axis=None)


def test_looks_without_ais_data_are_dropped_not_zeroed(stages, caplog):
    presence = io.read_stage("reference/presence_2km")
    later = presence[pd.to_datetime(presence["date"]) > pd.Timestamp(DAY)]
    io.write_stage("reference/presence_2km", later, "simulated")
    with pytest.raises(ValueError, match="no usable radar pass"):
        build(SPLIT)
    assert "3 cell passes fall outside the AIS data" in caplog.text


def test_missing_stage_file_fails_loudly(roots):
    """No coverage/exposure in the empty data root: raise, never return an empty table."""
    with pytest.raises(FileNotFoundError):
        build(SPLIT)


def test_null_length_mix_and_a_curve_from_the_future_fail_loudly(stages):
    with pytest.raises(ValueError, match="look-ahead"):
        build(Split(cutoff=date(2026, 10, 1)))
    io.CONFIG_PATH.write_text(
        io.CONFIG_PATH.read_text().replace("length_weights: [1, 1, 1, 1]", "length_weights: null")
    )
    with pytest.raises(ValueError, match="#365"):
        build(SPLIT)


@pytest.mark.slow
def test_simulated_season_gives_valid_looks_without_unlooked_days(roots):
    """A whole simulated season: only looked cell-days have a row, and every detection is counted.
    Detections per unit of exposure x p_detect are higher where AIS traffic is (#558)."""
    from sim.tests.season import simulate
    from validate.detect_prob import _report

    cfg = load(io.CONFIG_PATH)[0]
    simulate(cfg, cfg["seed"])
    cutoff = date.fromisoformat(json.loads(_report().read_text())["cutoff"])
    looks = check("engine/looks", build(Split(cutoff=cutoff)))
    exposure = io.read_stage("coverage/exposure")
    calm = exposure[exposure["calm"]]
    looked = set(zip(calm["cell_id"], calm["time_utc"].dt.date, strict=True))
    assert set(zip(looks["cell_id"], looks["date"], strict=True)) <= looked
    assert looks["date"].max() < cutoff and (looks["y"] == 0).mean() > 0.5
    d = io.read_stage("detect/detections")  # the simulator detects on calm passes only
    d = d[~d["ghost"] & (d["time_utc"].dt.date < cutoff)]
    assert looks["y"].sum() == pytest.approx(
        d["p_boat"].sum(), rel=0.05
    )  # a few sit off the sea cells
    seen, busy = looks["exposure"] * looks["p_detect"], looks["ais_hours"] > 0
    rate = [looks.loc[m, "y"].sum() / seen[m].sum() for m in (busy, ~busy)]
    assert rate[0] > 2 * rate[1]


def test_mean_p_matches_the_curve_for_many_winds_at_once():
    wind = np.array([[0.0, 2.0], [5.0, 9.0]])
    assert np.allclose(mean_p(CURVE, wind, [0, 8, 24], [1, 3]), _p(wind))


def test_gfw_looks_include_the_empty_ones(roots):
    """A simulated satellite over a sea with no boat near the region, plus 3 planted ones: every recovered pass is a
    look at both cells, and only the planted day has detections (#562)."""
    io.CONFIG_PATH.write_text(
        io.CONFIG_PATH.read_text().replace("radar_source: s1", "radar_source: gfw")
    )
    region_holds_the_cells()
    dets, truth = orbit(1, n_days=720, shift_day=9999)
    xa, ya = centroid(A)
    dets = dets.assign(x_m=dets["x_m"] + xa, y_m=dets["y_m"] + ya)
    over = truth[[bool(contains_xy(f, 0, 0)) for f in truth["footprint"]]]
    want: set[date] = set(over["date"])
    hit: date = over["date"].iloc[10]
    t = pd.Timestamp(hit, tz="UTC") + pd.Timedelta(hours=int(over["hour"].iloc[10]))
    dets = pd.concat([dets, pd.DataFrame({"x_m": [xa] * 3, "y_m": [ya] * 3, "time_utc": t})])
    lon, lat = to_wgs84(dets["x_m"].to_numpy(), dets["y_m"].to_numpy())
    (roots / "raw").mkdir()
    pd.DataFrame({"timestamp": dets["time_utc"], "lon": lon, "lat": lat}).to_parquet(
        roots / "raw" / "gfw_sar.parquet"
    )
    cells = pd.concat(
        [frame("reference/cells", cell_id=c, geometry=box(0, 0, 1, 1)) for c in (A, B)]
    )
    io.write_stage("reference/cells", cells, "simulated")
    spots = open_sea_spots(cells)
    days = [START, START + timedelta(days=719)]
    ais = pd.DataFrame(
        {"cell_id": A, "date": days, "vessel_type": "cargo", "speed_bin": "<2", "hours": [0.0, 2.0]}
    )
    io.write_stage("reference/presence_2km", ais, "simulated")

    looks = check("engine/looks", build(Split(cutoff=START + timedelta(days=720))))
    a = looks[looks["cell_id"] == A].set_index("date")
    assert set(a.index) <= want and len(a) > 0.95 * len(want)
    assert a["y"].sum() == 3 and a["y"].to_dict()[hit] == 3
    assert (looks.loc[looks["cell_id"] == B, "y"] == 0).all()
    assert (
        looks["p_detect"] == 1
    ).all()  # and one pass sees what GFW's grid spots in the cell cover (#649)
    assert a["exposure"].min() == pytest.approx(spots.loc[spots["cell_id"] == A, "share"].sum())


def _gfw_boats(roots, matched, at=A, off_m=(0, 0), land=None):
    """One boat per entry of `matched` at the cell `at` (off_m from its centre) in one simulated pass, and nothing else
    near the region. Only A is a sea cell; land is far away unless given."""
    text = io.CONFIG_PATH.read_text()
    io.CONFIG_PATH.write_text(text.replace("radar_source: s1", "radar_source: gfw"))
    region_holds_the_cells()
    dets, truth = orbit(1, n_days=720, shift_day=9999)
    xa, ya = centroid(A)
    over = truth[[bool(contains_xy(f, 0, 0)) for f in truth["footprint"]]]
    hit = pd.Timestamp(over["date"].iloc[10], tz="UTC") + pd.Timedelta(hours=int(over["hour"].iloc[10]))  # fmt: skip
    dets = dets.assign(x_m=dets["x_m"] + xa, y_m=dets["y_m"] + ya, matched=True)
    x, y = np.add(centroid(at), off_m)
    boats = pd.DataFrame({"x_m": x, "y_m": y, "time_utc": hit, "matched": matched})
    dets = pd.concat([dets.astype({"matched": object}), boats], ignore_index=True)
    lon, lat = to_wgs84(dets["x_m"].to_numpy(), dets["y_m"].to_numpy())
    (roots / "raw").mkdir()
    raw = {"timestamp": dets["time_utc"], "lon": lon, "lat": lat, "matched": dets["matched"].astype("boolean")}  # fmt: skip
    pd.DataFrame(raw).to_parquet(roots / "raw" / "gfw_sar.parquet")
    cells = frame("reference/cells", cell_id=A, geometry=box(0, 0, 1, 1))
    io.write_stage("reference/cells", cells, "simulated")
    open_sea_spots(cells, land)
    days = [START, START + timedelta(days=719)]
    ais = pd.DataFrame({"cell_id": A, "date": days, "vessel_type": "cargo", "speed_bin": "<2", "hours": [0.0, 2.0]})  # fmt: skip
    io.write_stage("reference/presence_2km", ais, "simulated")
    looks = check("engine/looks", build(Split(cutoff=START + timedelta(days=720))))
    return looks, looks["date"] == hit.date()


def test_boats_without_ais_are_counted_beside_all_boats(roots):
    """#582: two boats with AIS and one without. Looks that saw nothing are looks in both views."""
    looks, hit = _gfw_boats(roots, [True, False, True])
    assert looks.loc[hit, ["y", "y_no_ais"]].to_numpy().tolist() == [[3, 1]]
    assert (looks.loc[~hit, "y_no_ais"] == 0).all()
    seen = views(looks)
    assert list(seen) == ["all", "no_ais"] and len(seen["no_ais"]) == len(looks)
    assert [v["y"].sum() for v in seen.values()] == [3, 1]
    assert not any("y_no_ais" in v for v in seen.values())  # no view can see the other's count


def test_gfw_looks_stop_at_the_cutoff(roots):
    """The raw file and the AIS days reach a year further; none of it may come through."""
    _gfw_boats(roots, [True])
    cutoff = START + timedelta(days=360)
    looks = build(Split(cutoff=cutoff))
    assert len(looks) and looks["date"].max() < cutoff


def test_an_unknown_ais_match_is_not_a_boat_without_ais(roots, caplog):
    """The full view counts it. The other one leaves that look out: neither 0 nor 2 boats would be true."""
    looks, hit = _gfw_boats(roots, [True, False, None])
    assert looks.loc[hit, "y"].tolist() == [3] and looks["y_no_ais"].isna().tolist() == hit.tolist()
    assert "1 detections do not say whether they match AIS" in caplog.text
    seen = views(looks)
    assert len(seen["all"]) == len(looks) and len(seen["no_ais"]) == len(looks) - 1
    assert seen["no_ais"]["y"].sum() == 0


def test_boats_in_cells_that_are_nearly_all_land_are_reported(roots, caplog):
    """reference/cells leaves such cells out, so their boats are in no look: say how many (#643)."""
    looks, _ = _gfw_boats(roots, [True, False, False], at="2000_6_4")
    assert looks["y"].sum() == 0
    # the rest of the simulated sea has AIS and lies in no sea cell either
    assert "(2 without an AIS match) are in the region but on land" in caplog.text


def test_boats_outside_the_region_do_not_count_in_a_cell_its_edge_cuts(roots):
    """Such a cell's sea share covers its part inside the region only, so its boats must too: counting the
    others made one cell with 5 boats, 4 of them outside, unusual in both views of the real run (#643)."""
    lon, _ = to_wgs84(*centroid(A))
    text = io.CONFIG_PATH.read_text()
    io.CONFIG_PATH.write_text(text.replace("lon_min: -10.6,", f"lon_min: {float(lon):.6f},"))
    looks, _ = _gfw_boats(roots, [True, False], off_m=(-500, 0))
    assert looks["y"].sum() == 0


def test_the_strip_by_the_shore_is_never_looked_at(roots):
    """GFW reports nothing within 1 km of land (#646). A shore through the middle of A: its sea there is no look, and
    the rest of A counts only as much as the grid spots it has left."""
    x, y = centroid(A)
    looks, _ = _gfw_boats(
        roots, [False], off_m=(-400, 0), land=box(x - 5e4, y - 5e4, x - 900, y + 5e4)
    )
    assert len(looks) > 0 and looks["y"].sum() == 0  # the boat is about 500 m from land
    spots = io.read_stage("reference/gfw_spots")
    left = spots[spots["dist_m"] >= 1000]
    assert 0 < len(left) < len(spots)
    assert looks["exposure"].to_numpy() == pytest.approx(left["share"].sum())


def test_a_cell_all_within_the_strip_has_no_look(roots):
    x, y = centroid(A)
    with pytest.raises(ValueError, match="gfw_spots"):
        _gfw_boats(roots, [False], land=box(x - 5e4, y - 5e4, x + 900, y + 5e4))


def test_a_source_without_a_match_flag_has_only_the_full_view(stages, caplog):
    looks = build(SPLIT)
    assert list(views(looks)) == ["all"] and "y_no_ais" not in looks
    assert "only the full view" in caplog.text


def test_unknown_radar_source_fails_loudly(roots):
    io.CONFIG_PATH.write_text(
        io.CONFIG_PATH.read_text().replace("radar_source: s1", "radar_source: both")
    )
    with pytest.raises(ValueError, match="radar_source"):
        build(SPLIT)

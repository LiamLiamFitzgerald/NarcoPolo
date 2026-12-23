"""Behaviour maps: a planted lane and anchorage come back as shapes, and are followed from period to period."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from core import io
from core.schemas import check
from core.split import Split
from core.tests.test_schemas import frame
from engine.behaviours import build, run
from sim.worlds import lane_and_anchorage

CUTS, PERIOD, SHARE = [2, 6], 30, 0.8


def _build(presence, period=PERIOD, share=SHARE):
    cells, found = build(presence, CUTS, period, share)
    return check("engine/behaviours", cells), check("engine/shapes", found)


def _presence(*periods, speed_bin="<2", vessel_type="cargo"):
    """One day per period; each is {(ix, iy): hours}."""
    rows = [
        (f"2000_{x}_{y}", date(2025, 1, 1) + pd.Timedelta(days=k), vessel_type, speed_bin, h)
        for k, p in enumerate(periods)
        for (x, y), h in p.items()
    ]
    return pd.DataFrame(rows, columns=["cell_id", "date", "vessel_type", "speed_bin", "hours"])


def _row(*xs):
    return {(x, 0): 1.0 for x in xs}


@pytest.mark.parametrize("vessel_type", ["cargo", "fishing"])
def test_a_planted_lane_and_anchorage_come_back_as_two_shapes(vessel_type):
    presence, truth = lane_and_anchorage(0, n_days=120, shift_cells=0)
    cells, found = _build(presence.assign(vessel_type=vessel_type))
    assert set(found["shape_id"]) == {f"{vessel_type}-under_way-1", f"{vessel_type}-stopped-1"}
    assert (found.groupby("shape_id").size() == 4).all()  # one shape each, in every period
    for activity, planted in (("under_way", truth["lane"]), ("stopped", truth["anchorage"][0])):
        got = cells[(cells["activity"] == activity) & cells["shape_id"].notna()]
        for _, mine in got.groupby("period_start"):
            assert set(mine["cell_id"]) <= planted
            assert len(mine) > len(planted) / 2
    assert set(found["before"].dropna()) == set(found["after"].dropna()) == {"same"}


def test_an_anchorage_that_moves_halfway_is_seen_to_move():
    presence, _ = lane_and_anchorage(0, n_days=120, shift_cells=2)
    _, found = _build(presence)
    anchorage = found[found["activity"] == "stopped"]
    assert set(anchorage["shape_id"]) == {"cargo-stopped-1"}  # half of it overlaps: the same shape
    still, jump, after = anchorage["moved_m"].iloc[1:]
    assert jump == pytest.approx(4000, abs=1000)
    assert max(still, after) < 1000
    assert found.loc[found["activity"] == "under_way", "moved_m"].max() < 1500


def test_an_anchorage_that_jumps_clear_vanishes_and_another_appears():
    presence, truth = lane_and_anchorage(0, n_days=120, shift_cells=6)
    cells, found = _build(presence)
    a = found[found["activity"] == "stopped"].set_index("shape_id")
    assert list(a.index) == ["cargo-stopped-1"] * 2 + ["cargo-stopped-2"] * 2
    assert list(a["after"].iloc[:3]) == ["same", "vanished", "same"]
    assert list(a["before"].iloc[1:]) == ["same", "appeared", "same"]
    assert (
        set(cells.loc[cells["shape_id"] == "cargo-stopped-2", "cell_id"]) <= truth["anchorage"][1]
    )


def test_growth_shows_in_the_cells():
    _, found = _build(_presence(_row(0, 1), _row(0, 1, 2, 3)), period=1, share=0.99)
    assert list(found["cells"]) == [2, 4]
    assert found["shape_id"].nunique() == 1


def test_a_split_and_a_merge_are_ambiguous_and_the_largest_overlap_keeps_the_id():
    whole, parts = _row(*range(7)), _row(0, 1, 2, 3, 5, 6)
    _, found = _build(_presence(whole, parts, whole), period=1, share=0.99)
    assert list(found["shape_id"]) == [f"cargo-stopped-{i}" for i in (1, 1, 2, 1)]
    assert list(found["after"].iloc[:3]) == ["ambiguous"] * 3
    assert list(found["before"].iloc[1:]) == ["ambiguous"] * 3
    assert pd.isna(found["before"].iloc[0]) and pd.isna(found["after"].iloc[-1])


def test_a_behaviour_missing_for_a_period_vanishes_and_appears_again_as_new():
    away = _presence({}, _row(9), speed_bin="10-15")  # AIS worked that day: ships were elsewhere
    _, found = _build(pd.concat([_presence(_row(0), {}, _row(0)), away]), period=1)
    stopped = found[found["activity"] == "stopped"]
    assert list(stopped["shape_id"]) == ["cargo-stopped-1", "cargo-stopped-2"]
    assert stopped["after"].iloc[0] == "vanished" and stopped["before"].iloc[1] == "appeared"


def test_every_hour_is_kept_and_a_short_last_period_says_so():
    presence, _ = lane_and_anchorage(0, n_days=70, shift_cells=0)
    cells, found = _build(presence)
    assert cells["hours"].sum() == pytest.approx(presence["hours"].sum())
    assert list(found.groupby("period_start")["days"].first()) == [30, 30, 10]
    inside = cells.groupby(["period_start", "shape_id"])["hours"].sum()
    assert np.allclose(
        inside, found.set_index(["period_start", "shape_id"])["hours"].loc[inside.index]
    )


def test_speed_labels_are_read_and_a_straddling_cut_fails_loudly():
    labels = {"<2": "stopped", "0-2": "stopped", "2-4": "slow", "4-6": "slow", "6-10": "under_way"}
    labels |= {">25": "under_way", "8+": "under_way"}
    one = pd.concat([_presence(_row(i), speed_bin=b) for i, b in enumerate(labels)])
    cells, _ = _build(one)
    assert cells.set_index("cell_id")["activity"].to_dict() == {
        f"2000_{i}_0": a for i, a in enumerate(labels.values())
    }
    with pytest.raises(ValueError, match="straddles"):
        build(one, [3, 6], 30, 0.8)
    with pytest.raises(ValueError, match="unknown speed_bin"):
        _build(_presence(_row(0), speed_bin="fast"))


def test_a_period_without_any_ais_is_unknown_not_empty():
    with pytest.raises(ValueError, match="no AIS data at all"):
        _build(_presence(_row(0), {}, _row(0)), period=1)
    with pytest.raises(ValueError, match="no AIS presence"):
        _build(_presence())


def test_run_raises_until_decided_then_writes_both_stages_from_training_days(roots):
    presence, _ = lane_and_anchorage(0, n_days=60, shift_cells=0)
    ids = presence["cell_id"].unique()
    cells = pd.concat([frame("reference/cells", cell_id=c, geometry=box(0, 0, 1, 1)) for c in ids])
    io.write_stage("reference/cells", cells, "simulated")
    io.write_stage("reference/presence_2km", presence, "simulated")
    split = Split(cutoff=date(2025, 1, 31))
    with pytest.raises(ValueError, match="period_days, shape_share, speed_cuts_kn"):
        run(split)
    text = io.CONFIG_PATH.read_text()
    for key, value in (("speed_cuts_kn", CUTS), ("period_days", PERIOD), ("shape_share", SHARE)):
        assert f"{key}: null" in text
        text = text.replace(f"{key}: null", f"{key}: {value}")
    io.CONFIG_PATH.write_text(text)
    io.write_stage("reference/presence_2km", presence, "simulated")
    run(split)
    found = io.read_stage("engine/shapes")
    assert found["period_start"].nunique() == 1 and (found["days"] == 30).all()
    assert io.read_provenance("engine/behaviours") == "simulated"

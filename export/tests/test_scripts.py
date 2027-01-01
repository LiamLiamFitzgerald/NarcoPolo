"""The three hand-run data scripts (#442): each has a main() and runs on a small hand-made raw folder.
They read GFW files, which the simulator does not write, so the inputs are made here with a known answer."""

import json

import pandas as pd
import pytest

from export import europe_overview, europe_tiles, timeline


def _sar(rows):
    return pd.DataFrame(rows, columns=["timestamp", "lon", "lat", "matched"])


@pytest.fixture
def raw(tmp_path):
    days = pd.date_range("2025-06-02", periods=20 * 7, freq="D")  # 20 weeks, Mondays first
    rows = [
        (str(d), 2.0, 50.0, True) for d in days[::7]
    ]  # one AIS-matched vessel a week: pass days
    rows += [
        (str(days[-3]), 2.03, 50.02, False)
    ] * 6  # six vessels with no AIS in the last week only
    rows += [(str(days[-5]), 20.0, 40.0, False)]  # one in the Aegean, off the Ireland box
    _sar(rows).to_parquet(tmp_path / "gfw_sar.parquet")
    pres = pd.DataFrame(
        {
            "date": [days[-6].date(), days[-6].date(), days[0].date(), days[-1].date()],
            "lon": [2.03, 2.03, 20.0, 20.0],
            "lat": [50.02, 50.02, 40.0, 40.0],
            "speed_bin": ["<2", ">=2", "<2", ">=2"],
            "vessel_type": ["cargo", "cargo", "fishing", "fishing"],
            "hours": [3.0, 5.0, 1.0, 0.0],
        }
    )
    pres.to_parquet(tmp_path / "gfw_presence.parquet")
    return tmp_path


def test_timeline_main_flags_the_planted_week_and_keeps_the_rest_of_the_snapshot(raw, tmp_path):
    src, dst = tmp_path / "in.json", tmp_path / "out.json"
    src.write_text(json.dumps({"meta": {"T": "x"}, "cells": {}}))
    timeline.main([str(raw), str(src), str(dst)])
    snap = json.loads(dst.read_text())
    assert snap["meta"] == {"T": "x"}
    weeks = snap["cells"]["timeline"]["weeks"]
    past = [w for w in weeks if w["kind"] == "past"]
    assert (
        len(past) == timeline.PAST
        and [w["kind"] for w in weeks].count("forecast") == timeline.AHEAD
    )
    # six no-AIS vessels against a normal of zero: only the last week is unusual, in that one cell
    assert [len(w["cells"]) for w in past] == [0] * (timeline.PAST - 1) + [1]
    assert past[-1]["cells"][0][2] == 6


def test_europe_overview_main_counts_hours_and_vessels_per_cell(raw, tmp_path):
    land = tmp_path / "land.geojson"
    sq = [[0.0, 45.0], [1.0, 45.0], [1.0, 46.0], [0.0, 46.0], [0.0, 45.0]]
    land.write_text(
        json.dumps({"features": [{"geometry": {"type": "Polygon", "coordinates": [sq]}}]})
    )
    out = tmp_path / "europe.json"
    europe_overview.main([str(raw), str(land), str(out)])
    eu = json.loads(out.read_text())
    assert eu["totals"] == {"dark": 7, "matched": 20, "ship_hours": 9}
    cell = next(c for c in eu["cells"] if c[3] == 8.0)  # [i, j, slow h, all h, dark, matched]
    assert cell[2] == 3.0 and cell[4] == 6 and len(eu["land"]) == 1


def test_europe_tiles_main_writes_an_index_and_a_tile_per_sea_area(raw, tmp_path):
    out = tmp_path / "eu_tiles"
    europe_tiles.main([str(raw), str(out)])
    index = json.loads((out / "index.json").read_text())
    assert {t["id"] for t in index} == {p.stem for p in out.glob("*.json")} - {"index"}
    chan = json.loads((out / "channel.json").read_text())
    # the slowdown cell links to the six vessels two days later: 6 seen, a site worth checking
    assert chan["sites"] and chan["sites"][0]["reasons"][0].startswith("6 radar vessels")
    aegean = json.loads((out / "aegean.json").read_text())
    assert aegean["sites"] == [] and len(aegean["radar"]) == 0  # older than the 30 days shown

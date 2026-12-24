"""Known answers for the reported-cases score (#642): cases planted on truly unusual places score high, cases dropped at
random average 50, and the rival scores and the day test answer their own question only."""

import numpy as np
import pandas as pd
import pytest

from core.crs import to_utm, to_wgs84
from core.grid import centroid
from engine.layers import Fit
from engine.maps import build
from sim.worlds import small_hotspot
from validate.cases import CASES, cell_scores, day, groups, place, pooled, score

SIDE, CONTROLS = 20, 100


def _world(seed):
    """A sea with one 3-cell hotspot, mapped by the engine; the shore is its west edge."""
    w = small_hotspot(seed, side=SIDE, n_days=730, normal=0.05, extra=0.3)
    looks = w.looks.assign(y_no_ais=w.looks["y"])
    one = pd.Series("r0", index=w.cells["cell_id"])
    fit = Fit({"ais_hours": 0.0}, pd.DataFrame())
    maps = build(fit, w.looks, one, 60, 0.9, prior_rate=0.05).assign(view="no_ais")
    cells = w.cells.assign(dist_coast_m=w.cells["x_m"] + 1000.0)
    return w, looks, cell_scores(maps, looks, cells)


def _case(cell, **more):
    lon, lat = to_wgs84(*(np.array([v]) for v in centroid(cell)))
    base = {"id": cell, "event": "drugs", "kind": "landing", "radius_km": 3}
    return base | {"lat": lat[0], "lon": lon[0], "date_from": None, "date_to": None} | more


def test_planted_places_score_high_and_random_ones_average_fifty():
    rng, planted, chance = np.random.default_rng(0), [], []
    for seed in range(12):
        w, looks, sea = _world(seed)
        cases = [_case(min(w.truth["hot"]))]
        cases += [_case(c) for c in rng.choice(sea.index, 20, replace=False)]
        got = score(pd.DataFrame(cases), sea, looks, CONTROLS)["engine"].to_numpy()
        planted.append(got[0])
        chance += list(got[1:])
    assert np.mean(planted) > 95
    assert np.mean(chance) == pytest.approx(50, abs=6)  # 240 draws of sd 29: 1.9 each side


def test_distance_to_coast_says_nothing_among_alike_places_and_everything_in_the_whole_area():
    _, _, sea = _world(0)
    shore = min(sea.index, key=lambda c: centroid(c)[0])
    got = place(*centroid(shore), 3000, sea, CONTROLS)
    assert got["near_coast_any"] > 90
    x = sea["x_m"]
    middle = sea.index[x == x.iloc[SIDE // 2]]  # a whole column: single places scatter by 25 or so
    alike = [place(*centroid(c), 3000, sea, CONTROLS)["near_coast"] for c in middle]
    assert np.mean(alike) == pytest.approx(50, abs=10)


def test_a_place_radar_hardly_saw_is_left_out_not_scored_as_quiet():
    w, looks, sea = _world(0)
    gone = w.cells["cell_id"].iloc[0]
    x, y = centroid(gone)
    far = sea[np.hypot(sea["x_m"] - x, sea["y_m"] - y) > 3000]
    assert place(x, y, 3000, far, CONTROLS) == {}
    assert score(pd.DataFrame([_case(gone)]), far, looks, CONTROLS).empty
    with pytest.raises(ValueError, match="other places"):
        place(x, y, 3000, sea, len(sea))


def _days(y):
    """One look a day at one cell."""
    when = pd.date_range("2025-01-01", periods=len(y)).date
    return pd.DataFrame({"cell_id": "a", "date": when, "y": np.asarray(y, float)})


def test_the_day_is_judged_against_other_days_at_the_same_place():
    y = np.zeros(200)
    y[100] = 3
    at = pd.Timestamp("2025-01-01") + pd.Timedelta(days=100)
    looks = _days(y)
    busy = day(looks, at, at)
    assert busy["day"] == 100 and busy["day_boats"] == 3 and busy["day_looks"] == 2
    next_day = at + pd.Timedelta(days=1)
    assert day(looks, next_day, next_day)["day"] == 100  # the day before counts
    quiet = at + pd.Timedelta(days=30)
    assert day(looks, quiet, quiet)["day"] == pytest.approx(50, abs=1)  # ties are chance
    unseen = looks[~looks["date"].isin([(quiet - pd.Timedelta(days=1)).date(), quiet.date()])]
    assert day(unseen, quiet, quiet) == {"day_looks": 0}  # not looked at is no answer


def test_touching_cases_are_one_vote_and_the_test_keeps_its_level():
    near = pd.DataFrame(
        {
            "lat": [36.0, 36.0, 40.0],
            "lon": [-5.6, -5.65, -5.6],
            "radius_km": 3,
            "engine": [90.0, 70, 50],
        }
    )
    assert len(set(groups(near))) == 2
    n, mean, _ = pooled(near, "engine")
    assert (n, mean) == (2, 65)
    rng = np.random.default_rng(0)
    apart = near.iloc[[0] * 5].assign(lat=np.arange(5) + 40.0).reset_index(drop=True)
    p = [pooled(apart.assign(engine=100 * rng.random(5)), "engine")[2] for _ in range(1000)]
    assert np.mean(np.array(p) < 0.05) == pytest.approx(0.05, abs=0.02)
    assert pooled(apart.assign(engine=95.0), "engine")[2] < 0.001


def test_the_list_is_complete_and_in_bounds():
    c = pd.read_csv(CASES, parse_dates=["date_from", "date_to"])
    text = ["id", "event", "kind", "place_as_reported", "position_from", "source"]
    assert c[text].notna().all(axis=None) and c["id"].is_unique
    assert c["position_from"].str.contains("https://").all()  # an open or official source
    assert c["source"].str.startswith("https://").all() and (c["radius_km"] > 0).all()
    assert c["lat"].between(35, 61).all() and c["lon"].between(-11, 30).all()
    assert (c["date_from"].isna() == c["date_to"].isna()).all()
    known = c.dropna(subset=["date_from"])
    assert (known["date_from"] <= known["date_to"]).all()
    assert known["date_from"].min() >= pd.Timestamp("2024-11-28")
    assert known["date_to"].max() <= pd.Timestamp("2026-11-26")
    x, _ = to_utm(c["lon"], c["lat"])
    assert np.isfinite(x).all()

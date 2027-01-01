"""Every place in one category (#611) and every flag in words (#598), on a sea with one of each planted."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from core import io
from core.config import load
from core.grid import centroid
from core.schemas import check
from core.split import Split
from engine import evidence, findings, judge, maps
from engine.findings import CATEGORIES

START = date(2025, 1, 1)
VISITOR, PARTY, LANE, THIN = "2000_3_3", "2000_12_3", "2000_3_12", "2000_12_12"


@pytest.fixture(scope="module")
def sea():
    """16 x 16 cells, a look every second day for two years, 0.005 boats per look. Planted: a boat without AIS every
    week at one spot, 14 boats on one day at another, a cargo lane with AIS, and a cell looked at 20 times."""
    cfg = load(io.CONFIG_PATH)[0]
    cfg = {**cfg, "engine": {**cfg["engine"], "n_regions": 4, "null_finer": 1}}
    rng = np.random.default_rng(0)
    ids = [f"2000_{i}_{j}" for i in range(16) for j in range(16)]
    days = [START + timedelta(days=2 * k) for k in range(365)]
    lk = pd.MultiIndex.from_product([days, ids], names=["date", "cell_id"]).to_frame(index=False)
    lk = lk.assign(exposure=1.0, p_detect=1.0, ais_hours=0.0, y_fixed=0.0)
    n = lk["date"].map({d: k for k, d in enumerate(days)})
    lane = lk["cell_id"] == LANE
    lk.loc[lane, "ais_hours"] = 5.0
    dark = rng.poisson(0.005, len(lk)) + ((lk["cell_id"] == VISITOR) & (n % 7 == 3))
    dark += 14 * ((lk["cell_id"] == PARTY) & (n == 200))
    ais = rng.poisson(0.02 * lk["ais_hours"])
    lk = lk.assign(y=(dark + ais).astype(float), y_no_ais=dark.astype(float))
    lk = lk[(lk["cell_id"] != THIN) | (n < 20)].reset_index(drop=True)
    split = Split(cutoff=days[-1] + timedelta(days=1))
    regions, models, found = judge(lk, split, cfg)
    grid = pd.concat(
        [
            maps.build(models[v], x, regions, 60, 0.9, 0.005, view=v)
            for v, x in (("all", lk), ("no_ais", lk.assign(y=lk["y_no_ais"])))
        ]
    )
    # one sighting per boat, at the middle of its cell
    boats = lk.loc[lk.index.repeat(lk["y"].astype(int))]
    with_ais = boats.groupby(level=0).cumcount() >= boats["y_no_ais"]
    xy = np.array([centroid(c) for c in boats["cell_id"]])
    seen = boats[["cell_id", "date"]].assign(
        x_m=xy[:, 0], y_m=xy[:, 1], matched=with_ais.astype("boolean")
    )
    return lk, regions, found, grid, seen, cfg


def test_every_place_has_one_category_and_a_regular_visitor_is_never_named(sea):
    lk, regions, found, grid, _, _ = sea
    out = check("engine/places", findings.places(found, grid, lk, regions))
    assert len(out) == 2 * len(regions) and set(out["category"]) <= set(CATEGORIES)
    for view, p in out.groupby("view"):
        p = p.set_index("cell_id")["category"]
        assert p[VISITOR] == "unnamed_pattern", view
        assert p[THIN] == "not_enough_looks", view
        assert (p == "quiet").mean() > 0.5
    p = out[out["view"] == "no_ais"].set_index("cell_id")["category"]
    assert p[PARTY] in (
        "odd_day",
        "unnamed_pattern",
    )  # 14 boats in one day also make the busiest spot
    p = out[out["view"] == "all"].set_index("cell_id")
    assert (p.loc[[LANE], "boats"] > 20).all()


def test_a_cell_its_traffic_explains_is_named_and_a_burst_alone_is_an_odd_day(sea):
    """The precedence on its own: no flag at all, then a burst in the party's region only."""
    lk, regions, found, grid, _, _ = sea
    calm = found.assign(flag=False)
    p = findings.places(calm, grid, lk, regions).set_index(["view", "cell_id"])["category"]
    assert p["all", LANE] == "named_pattern" and p["all", VISITOR] == "quiet"
    burst = (found["view"] == "no_ais") & (found["kind"] == "burst")
    burst &= found["region_id"] == regions[PARTY]
    day = START + timedelta(days=400)
    one = calm.assign(flag=burst).assign(
        start_date=found["start_date"].where(~burst, day),
        window_days=found["window_days"].where(~burst, 1.0),
    )
    p = findings.places(one, grid, lk, regions).set_index(["view", "cell_id"])["category"]
    assert p["no_ais", PARTY] == "odd_day" and p["all", PARTY] == "quiet"


def test_every_flag_is_explained_in_words_that_match_the_numbers(sea):
    lk, regions, found, _, seen, cfg = sea
    share = cfg["engine"]["false_alarms_per_region_year"] / 2
    rate = evidence.chance_rate(lk, share)
    out = check("engine/findings", findings.explain(found, seen, lk, regions, rate))
    assert len(out) == found["flag"].sum() > 0
    spot = out[
        (out["kind"] == "cluster")
        & (out["view"] == "no_ais")
        & (out["region_id"] == regions[VISITOR])
    ]
    text = spot["text"].item()
    assert f"{spot['boats'].item()} boats without AIS on 365 days with a radar pass" in text
    assert "worth checking" in text and "1 test in 501" in text
    party = out[(out["kind"] == "burst") & (out["view"] == "no_ais")]
    assert len(party) == 1 and " on 5 February 2026, of " in party["text"].item()
    assert party["boats"].item() >= 14
    assert not out["text"].str.contains("smuggl|suspicious|criminal", case=False).any()
    assert findings.explain(found.assign(flag=False), seen, lk, regions, rate).empty


def test_a_spell_names_its_own_spot_and_days_and_marks_only_the_boats_seen_then(sea):
    lk, regions, found, maps, seen, _ = sea
    dark = seen[seen["matched"].eq(False) & (seen["cell_id"] == VISITOR)]
    first = pd.to_datetime(dark["date"]).min()
    days = pd.to_datetime(dark["date"])
    inside = int((days < first + pd.Timedelta(days=16)).sum())
    row = found.iloc[[0]].assign(
        view="no_ais", kind="spell", region_id=regions[VISITOR], cells=VISITOR,
        start_date=first.date(), window_days=16.0, llr=20.0, threshold=10.0, flag=True,
    )  # fmt: skip
    out = findings.explain(row, seen, lk, regions, 0.002).iloc[0]
    assert out["boats"] == inside and 0 < inside < len(dark) and out["km2"] == 4
    assert (
        "One spot was busier than usual" in out["text"] and f"of {len(dark)} in the" in out["text"]
    )
    where = findings.places(row, maps, lk, regions)
    odd = where[(where["view"] == "no_ais") & (where["category"] == "odd_day")]
    assert list(odd["cell_id"]) == [VISITOR]


def test_a_flag_without_ais_counts_only_boats_without_ais(sea):
    """At the cargo lane most boats are on AIS. The view without AIS must say how many are not, the other view all."""
    lk, regions, found, _, seen, _ = sea
    here = seen[seen["cell_id"] == LANE]
    dark = int(here["matched"].eq(False).sum())
    row = found.iloc[[0]].assign(kind="cluster", cells=LANE, region_id=regions[LANE], flag=True,
                                 llr=20.0, threshold=10.0)  # fmt: skip
    boats = {
        v: findings.explain(row.assign(view=v), seen, lk, regions, 0.002).iloc[0]["boats"]
        for v in ("no_ais", "all")
    }
    assert boats == {"no_ais": dark, "all": len(here)} and 0 < dark < len(here) / 2


def test_a_chance_is_said_in_words():
    assert findings._one_in(0.01) == "about 1 test in 100"
    assert findings._one_in(0.0004) == "about 1 test in 2,500"
    assert findings._one_in(1 / 9991) == "fewer than 1 test in 10,000"

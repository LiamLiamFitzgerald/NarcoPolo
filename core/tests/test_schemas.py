import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest
from pandera.errors import SchemaErrors
from shapely.geometry import Point, box

from core.schemas import SCHEMAS, check

T = pd.Timestamp("2026-11-27T12:00:00Z")


def row(**kw):
    return {k: [v] for k, v in kw.items()}


VALID = {
    "reference/cells": row(
        cell_id="2000_0_0",
        level=2000,
        geometry=box(0, 0, 2000, 2000),
        inshore_frac=np.nan,
        lane=False,
        anchorage=False,
        port_zone=False,
        exclusion=False,
        dist_coast_m=500.0,
        static_frac=0.1,
        sea_frac=0.9,
    ),
    "reference/piers": row(pier_id="p1", name="Pier", geometry=Point(1, 1), road_access=True),
    "reference/land": row(id=0, geometry=box(0, 0, 2000, 1000)),
    "reference/closed_areas": row(
        area_id="a1",
        name="Closure A",
        type="closure",
        start_date=pd.Timestamp("2026-08-01"),
        end_date=pd.Timestamp("2026-11-27"),
        geometry=box(0, 0, 2000, 2000),
    ),
    "fuse/fisheries": row(
        cell_id="2000_0_0",
        week=pd.Timestamp("2026-11-23").date(),
        count=4.0,
        mu=0.5,
        y_fish=4.5,
        y_fish_lo=2.0,
        y_fish_hi=9.0,
        p_mid=0.001,
        flag=True,
        in_closed_area=True,
        reasons=["unusual: worth checking"],
        top_harbours=["p1", "p2"],
        top_harbours_hours=[0.5, 1.0],
        lens="fisheries",
    ),
    "reference/travel_hours": row(cell_id="2000_0_0", pier_id="p1", hours=0.5),
    "engine/looks": row(
        cell_id="2000_0_0",
        date=pd.Timestamp("2026-11-23").date(),
        exposure=0.8,
        p_detect=0.3,
        y=2.0,
        y_fixed=0.0,
        y_no_ais=1.0,
        ais_hours=1.5,
    ),
    "engine/regions": row(cell_id="2000_0_0", region_id="r1"),
    "engine/findings": row(
        view="no_ais",
        region_id="r3",
        kind="cluster",
        lon=-9.2,
        lat=51.3,
        km2=8.0,
        boats=9,
        times_bar=1.4,
        chance=0.001,
        text="One spot is busier than the rest of its area.",
    ),
    "engine/places": row(view="all", cell_id="2000_0_0", category="quiet", boats=0.0),
    "engine/forecast": row(
        view="no_ais",
        cell_id="2000_0_0",
        date=pd.Timestamp("2026-11-28").date(),
        known=0.001,
        residual=0.02,
        residual_lo=0.01,
        residual_hi=0.03,
    ),
    "engine/maps": row(
        view="all",
        cell_id="2000_0_0",
        season="all",
        known_rate=0.2,
        residual_rate=0.05,
        residual_lo=0.01,
        residual_hi=0.1,
        looks=80,
        trusted=True,
    ),
    "engine/sightings": row(
        cell_id="2000_0_0",
        region_id="r1",
        date=pd.Timestamp("2026-11-27").date(),
        time_utc=T,
        x_m=1.0,
        y_m=2.0,
        weight=1.0,
        length_m=np.nan,
        matched=False,
        scene=None,
        object=None,
        dist_coast_m=500.0,
        sea_frac=0.9,
        inshore_frac=np.nan,
        static_frac=np.nan,
        lane=None,
        anchorage=None,
        port_zone=True,
        exclusion=False,
        sun_up=None,
        moon_phase=0.6,
        mu_known=0.1,
        mu_residual=0.05,
    ),
    "engine/suspects": row(
        lon=-10.55,
        lat=51.22,
        cell_id="2000_0_0",
        days=4,
        first_date=pd.Timestamp("2025-01-01").date(),
        last_date=pd.Timestamp("2026-11-01").date(),
        dist_coast_m=500.0,
        looked_days=280,
    ),
    "engine/evidence": row(
        view="no_ais",
        region_id="r1",
        kind="recurrence",
        llr=12.0,
        threshold=9.5,
        chance=0.001,
        flag=True,
        start_date=None,
        period_days=29.5,
        phase_days=3.0,
        window_days=3.0,
        cycles=6.0,
        cells=None,
    ),
    "engine/behaviours": row(
        period_start=pd.Timestamp("2026-11-01").date(),
        vessel_type="cargo",
        activity="stopped",
        cell_id="2000_0_0",
        hours=12.0,
        shape_id=None,
    ),
    "engine/shapes": row(
        period_start=pd.Timestamp("2026-11-01").date(),
        days=26,
        vessel_type="cargo",
        activity="stopped",
        shape_id="cargo-stopped-1",
        cells=3,
        hours=40.0,
        share=0.7,
        x_m=1000.0,
        y_m=1000.0,
        moved_m=np.nan,
        before="appeared",
        after=None,
    ),
    "coverage/exposure": row(
        cell_id="2000_0_0",
        pass_id="s1",
        time_utc=T,
        covered_frac=0.5,
        wind_ms=3.0,
        hs_m=1.0,
        calm=True,
        exposure_small=0.5,
        post_storm=False,
    ),
    "detect/detections": row(
        det_id="d1",
        pass_id="s1",
        time_utc=T,
        x_m=1.0,
        y_m=2.0,
        peak_ratio_vv_db=6.0,
        peak_ratio_vh_db=3.0,
        pol_agree=True,
        n_px=4,
        size_class="small",
        ghost=False,
        p_boat=0.7,
    ),
    "match/events": row(
        event_id="e1",
        event_type="slowdown",
        time_utc=T,
        x_m=1.0,
        y_m=2.0,
        cell_id="2000_0_0",
        p=1.0,
        duration_min=30.0,
        ship_key="abc",
        matched=False,
        ais_checked=True,
    ),
    "aggregate/observed": row(
        cell_id="2000_0_0",
        level=2000,
        date=pd.Timestamp("2026-11-27").date(),
        event_type="dark_small",
        count=1.0,
        exposure=2.0,
    ),
    "forecast/expected": row(
        cell_id="2000_0_0",
        date=pd.Timestamp("2026-11-27").date(),
        event_type="dark_small",
        mu=1.0,
        phi=1.0,
        lo90=0.0,
        hi90=3.0,
        model="ewma",
        fold=None,
    ),
    "fuse/cells": row(
        cell_id="2000_0_0",
        date=pd.Timestamp("2026-11-27").date(),
        event_type="slowdown",
        p_mid=0.04,
        bh_flag=False,
        gi_z=1.2,
        cusum_s=0.0,
        context=0.5,
        U=0.9,
        y=1.4,
        y_week=1.1,
        agreement=2,
    ),
    "fuse/sites": row(
        site_id="s1",
        x_m=1.0,
        y_m=2.0,
        n_slowdowns=3,
        S=1.5,
        p_perm=0.02,
        bh_flag=True,
        recurrence=2,
        followup_unobserved=0,
        followup_pending=0,
        agreement=3,
        reasons=["recurs"],
        top_piers=["p1"],
    ),
    "fuse/piers": row(pier_id="p1", P_j=0.3),
    "fuse/links": row(site_id="s1", L=0.6, age_days=4.0),
    "reference/presence_2km": row(
        cell_id="2000_0_0", date="2026-11-27", vessel_type="cargo", speed_bin="0-2", hours=1.5
    ),
    "reference/gfw_spots": row(lon=-9.0, lat=51.4, cell_id="2000_0_0", share=0.19, dist_m=5000.0),
    "coverage/weather_daily": row(
        cell_id="2000_0_0", date="2026-11-27", wind_max_ms=7.0, hs_max_m=1.2
    ),
    "validate/pboat_training": row(
        pass_id="pass_000",
        cell_id="2000_0_0",
        date="2026-11-27",
        peak_ratio_vv_db=9.0,
        peak_ratio_vh_db=6.5,
        pol_agree=True,
        n_px=3,
        ghost=False,
        label=True,
    ),
}


def frame(name, **over):
    d = {**VALID[name], **{k: [v] for k, v in over.items()}}
    return pd.DataFrame(d)


def test_every_schema_has_a_valid_example():
    assert set(VALID) == set(SCHEMAS)
    for name in SCHEMAS:
        check(name, frame(name))


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("aggregate/observed", {"count": 1.0, "exposure": 0.0}),  # the spec's schema test
        ("aggregate/observed", {"exposure": -1.0}),
        ("aggregate/observed", {"event_type": "smuggling"}),
        ("coverage/exposure", {"time_utc": pd.Timestamp("2026-11-27T12:00:00")}),  # naive time
        ("detect/detections", {"p_boat": 1.2}),
        ("detect/detections", {"size_class": "huge"}),
        ("fuse/cells", {"agreement": 5}),
        ("fuse/cells", {"U": -0.1}),
        ("fuse/sites", {"p_perm": 2.0}),
        ("fuse/sites", {"reasons": "recurs"}),  # a string is not a list of str
        ("forecast/expected", {"lo90": 5.0, "hi90": 3.0}),
        ("forecast/expected", {"mu": -1.0}),
        ("reference/cells", {"sea_frac": 0.1}),
        ("reference/cells", {"level": 500}),
        ("match/events", {"p": 1.5}),
        ("reference/presence_2km", {"hours": -0.1}),
        ("reference/presence_2km", {"speed_bin": 2.0}),  # GFW's str label, not a number (#208)
        ("coverage/weather_daily", {"hs_max_m": np.nan}),  # unknown ERA5 is no row, not NaN
        ("coverage/weather_daily", {"wind_max_ms": -1.0}),
        ("validate/pboat_training", {"n_px": 0}),
        ("validate/pboat_training", {"label": None}),
        ("match/events", {"event_type": "dark_large"}),
        ("reference/closed_areas", {"type": "park"}),
        ("reference/closed_areas", {"start_date": pd.Timestamp("2026-12-01")}),  # after end_date
        ("reference/closed_areas", {"end_date": pd.Timestamp("2026-11-27T06:00")}),  # not a date
        ("fuse/fisheries", {"lens": "drop-off"}),
        ("fuse/fisheries", {"week": pd.Timestamp("2026-11-23T12:00")}),
        ("fuse/fisheries", {"top_harbours_hours": [0.5]}),  # not the length of top_harbours
        ("fuse/fisheries", {"top_harbours_hours": [0.5, -1.0]}),
        ("fuse/fisheries", {"top_harbours_hours": ["0.5", "1"]}),
        ("fuse/fisheries", {"y_fish_lo": 10.0}),  # above y_fish_hi
        ("fuse/fisheries", {"p_mid": 1.5}),
        ("fuse/fisheries", {"in_closed_area": "yes"}),
        ("fuse/sites", {"top_piers_hours": [0.5, 1.0]}),  # top_piers has one pier
        ("fuse/sites", {"check_outside_fishing": "maybe"}),
        ("fuse/sites", {"check_rare_slowdown": None}),  # only check_outside_fishing may be unknown
        ("engine/looks", {"exposure": -0.5}),
        ("engine/looks", {"y_no_ais": 3.0}),  # more than y
        ("engine/maps", {"view": "ais"}),
        ("engine/maps", {"residual_lo": 1.0}),  # above residual_hi
        ("engine/maps", {"season": "winter"}),
        ("engine/forecast", {"residual_lo": 1.0}),  # above residual_hi
        ("engine/places", {"category": "suspicious"}),
        ("engine/findings", {"times_bar": 0.9}),  # not a flag
        ("engine/evidence", {"kind": "smuggling"}),
        ("engine/sightings", {"length_m": -1.0}),
        ("engine/sightings", {"moon_phase": 1.5}),
        ("engine/behaviours", {"activity": "loitering"}),
        ("engine/shapes", {"before": "vanished"}),
    ],
)
def test_broken_rule_is_rejected(name, bad):
    with pytest.raises(pa.errors.SchemaErrors):
        check(name, frame(name, **bad))


def test_extra_column_rejected_so_ship_ids_cannot_leak_past_match():
    for name in ("fuse/cells", "fuse/sites", "engine/sightings"):
        with pytest.raises(pa.errors.SchemaErrors):
            check(name, frame(name).assign(ship_key="abc"))


def test_unobserved_row_with_zero_count_is_fine_and_ints_are_coerced():
    out = check("aggregate/observed", frame("aggregate/observed", count=0, exposure=0))
    assert out["count"].dtype == float


def test_learning_columns_are_optional_but_checked():
    check("fuse/sites", frame("fuse/sites"))  # without them
    check(
        "fuse/sites",
        frame(
            "fuse/sites", p_comb=0.01, comb_flag=True, agreement_merged=2, p_site=0.4, model_rung=1
        ),
    )
    with pytest.raises(SchemaErrors):
        check("fuse/sites", frame("fuse/sites", p_site=1.5))


@pytest.mark.parametrize(
    "name",
    [
        "reference/presence_2km",
        "coverage/weather_daily",
        "engine/looks",
        "engine/maps",
        "engine/forecast",
        "engine/findings",
        "engine/places",
        "engine/evidence",
        "engine/behaviours",
        "engine/shapes",
        "engine/suspects",
    ],
)
def test_one_row_per_key(name):  # #208
    with pytest.raises(SchemaErrors):
        check(name, pd.concat([frame(name)] * 2))


@pytest.mark.parametrize("event_type", ["dark_small", "dark_medium", "slowdown"])
def test_dark_medium_is_an_event_type_everywhere(event_type):  # #344, #345
    for name in ("match/events", "aggregate/observed", "forecast/expected", "fuse/cells"):
        check(name, frame(name, event_type=event_type))


def test_briefing_card_columns_are_optional_and_unknown_is_na():  # #320
    check("fuse/sites", frame("fuse/sites"))
    full = {"check_rare_slowdown": True, "check_followup_seen": False, "top_piers_hours": [0.4]}
    for outside in (True, False, None):
        out = check("fuse/sites", frame("fuse/sites", check_outside_fishing=outside, **full))
        assert out["check_outside_fishing"].dtype == "boolean"
        assert (
            pd.isna(out["check_outside_fishing"][0])
            if outside is None
            else out["check_outside_fishing"][0] == outside
        )
    empty = frame("fuse/sites", top_piers=[], top_piers_hours=[])  # no reachable pier: both empty
    check("fuse/sites", empty)
    check(
        "fuse/sites", frame("fuse/sites", top_piers_hours=np.array([1]))
    )  # ints from Arrow are numbers


def test_fisheries_allows_unknown_closed_area_and_undated_areas():  # #346, #322
    out = check("fuse/fisheries", frame("fuse/fisheries", in_closed_area=None))
    assert out["in_closed_area"].isna().all() and out["in_closed_area"].dtype == "boolean"
    check(
        "reference/closed_areas",
        frame("reference/closed_areas", start_date=pd.NaT, end_date=pd.NaT),
    )
    check(
        "reference/closed_areas",
        frame("reference/closed_areas", type="protected_area", end_date=pd.NaT),
    )

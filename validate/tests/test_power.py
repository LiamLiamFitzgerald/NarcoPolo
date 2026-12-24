from datetime import date

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from core import io
from core.config import load
from core.split import Split
from engine import judge
from sim.tests.season import simulate
from sim.worlds import known_plus_residual
from validate.power import (
    KINDS,
    Sea,
    _power,
    _power_block,
    _power_table,
    _records,
    _sf,
    arrivals,
    boats_seen,
    night_quarters,
    plant,
    scenarios,
    summary,
)


def test_power_gain_p01_vs_p04():
    """Empirical power of the window-total test, on counts drawn at the comparison rates, matches the exact value;
    BH over many null and a few raised cells keeps the false-discovery share at or below q."""
    cfg = load(io.CONFIG_PATH)[0]
    sim, v, q = cfg["sim"], cfg["validate"], cfg["p6"]["fdr_q"]
    alpha, days, reps = (
        float(v["power_alpha"]),
        28,
        20000,
    )  # 28 = a full four-week evaluation window
    rng = np.random.default_rng(cfg["seed"] + 351)
    powers = {}
    for p in sim["p_detect_scenarios"]:
        M = sim["baseline_rate"] * p * days
        for r in v["power_rate_ratios"]:
            exact = _power(np.array([M]), np.array([1.0]), r, alpha)[0]
            x = rng.poisson(r * M, reps)
            emp = float((_sf(x, M, 1.0) <= alpha).mean())
            assert abs(emp - exact) <= 4 * np.sqrt(exact * (1 - exact) / reps) + 1e-3, (
                p,
                r,
                emp,
                exact,
            )
            powers[p, r] = exact
    lo, hi = sorted(sim["p_detect_scenarios"])
    assert all(powers[hi, r] > powers[lo, r] for r in v["power_rate_ratios"])
    # overdispersed nulls: phi > 1 widens the tail, so the same raise is harder to flag
    M = sim["baseline_rate"] * hi * days
    assert _power(np.array([M]), np.array([3.0]), 3, alpha)[0] < powers[hi, 3]

    # BH: 950 null cells, 50 at rate ratio 3, false-discovery share averaged over runs <= q
    n0, n1, runs, M = 950, 50, 200, sim["baseline_rate"] * hi * days
    fdp = []
    for _ in range(runs):
        x = np.concatenate([rng.poisson(M, n0), rng.poisson(3 * M, n1)])
        flag = multipletests(_sf(x, M, 1.0), alpha=q, method="fdr_bh")[0]
        fdp.append(flag[:n0].sum() / max(flag.sum(), 1))
    assert np.mean(fdp) <= q


def test_power_nan_where_unobserved():
    assert np.isnan(_power(np.array([np.nan, 0.0]), np.array([1.0, 1.0]), 2, 0.001)).all()


@pytest.fixture(scope="module")
def sim_world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("w")
    mp = pytest.MonkeyPatch()
    mp.setenv("NARCO_DATA", str(tmp / "data"))
    mp.setenv("NARCO_RAW", str(tmp / "raw"))
    simulate(load(io.CONFIG_PATH)[0], 20261127)
    yield tmp
    mp.undo()


@pytest.mark.slow
def test_power_table_on_the_simulator(sim_world):
    exp, obs = io.read_stage("forecast/expected"), io.read_stage("aggregate/observed")
    t = _power_table(exp, obs, 0.001, [2.0, 3.0])
    fine = obs[(obs["level"] == 2000) & (obs["event_type"] == "dark_small")]
    assert set(t["cell_id"]) == set(fine["cell_id"])
    unseen = t["cell_days"] == 0
    assert (
        unseen.any() and t.loc[unseen, ["mu_per_day", "power_rr2", "power_rr3"]].isna().all().all()
    )
    seen = t[~unseen & (t["mu_window"] > 0)]
    assert seen["power_rr3"].between(0, 1).all() and (seen["power_rr3"] >= seen["power_rr2"]).all()
    block = _power_block()
    assert block["n_observed_cells"] == int(t["mu_window"].notna().sum())
    assert len(block["scenarios"]) == len(load(io.CONFIG_PATH)[0]["sim"]["p_detect_scenarios"])
    assert all(0 <= s <= 1 for s in block["share_with_power_at_least_min"].values())


# --- #574: planted boats ---

VISIT = {"shape": "regular", "every_days": 7, "boats": 1, "stay_h": 24, "arrival": "any", "radar_sees": 1}  # fmt: skip
ALWAYS = np.ones((364, 96), bool)


@pytest.mark.parametrize(
    ("change", "share"),
    [
        ({}, 1 / 2),  # a 24 h stay holds exactly one 06:30, and every second day has a pass
        ({"stay_h": 6}, 1 / 2 * 6 / 24),
        ({"stay_h": 6, "radar_sees": 0.5}, 1 / 2 * 6 / 24 * 1 / 2),
        ({"stay_h": 6, "boats": 4}, 1 / 2 * 6 / 24 * 4),
        ({"stay_h": 0, "boats": 4}, 0),
    ],
)
def test_radar_sees_the_right_share_of_the_visits(change, share):
    """52 weekly visits and a pass at 06:30 every second day: the boats radar counts are known exactly on average."""
    plan, rng = {**VISIT, **change}, np.random.default_rng(0)
    rows = np.arange(182)
    boats = [
        boats_seen(rows, 2 * rows + 6.5 / 24, arrivals(plan, ALWAYS, 1, rng), plan, rng)[0].sum()
        for _ in range(400)
    ]
    assert np.mean(boats) == pytest.approx(52 * share, rel=0.08)


def test_visits_come_on_time_and_night_arrivals_come_at_night():
    rng = np.random.default_rng(0)
    gaps = np.diff(arrivals(VISIT, ALWAYS, 1, rng))
    assert np.mean(gaps) == pytest.approx(7, abs=0.1) and gaps.min() > 4 and gaps.max() < 10
    week = arrivals({**VISIT, "shape": "stretch", "weeks": 2}, ALWAYS, 1, rng)
    assert (np.diff(np.floor(week)) == 1).all() and len(week) == 14

    night = night_quarters(pd.Timestamp("2025-01-01"), 364, 500e3, 5.7e6)  # 9 W, 51.4 N
    assert (
        night[355, 26] and night[355, 73]
    )  # December: both passes, 06:30 and 18:15 UTC, are in the dark
    assert not night[171, 26] and not night[171, 73]  # June: neither is
    t = arrivals({**VISIT, "arrival": "night"}, night, 1, rng)
    assert night[t.astype(int), (t % 1 * 96).astype(int)].all()


@pytest.fixture(scope="module")
def sea():
    """known_plus_residual, one pass per look at 06:30, with a budget of 5% per kind; half its boats have no AIS, and
    all of those in one cell are a listed fixed object."""
    cfg = load(io.CONFIG_PATH)[0]
    few = {"n_regions": 6, "false_alarms_per_region_year": 0.2, "null_shuffles": 999}
    cfg = {**cfg, "engine": {**cfg["engine"], **few}}
    lk = known_plus_residual(0, n_days=364, beta=0.05, hotspot_rate=0.5).looks
    lk["y_no_ais"] = np.random.default_rng(0).binomial(lk["y"].astype(int), 0.5).astype(float)
    lk["y_fixed"] = lk["y_no_ais"].where(lk["cell_id"] == "2000_0_0", 0.0)
    day = pd.to_datetime(lk["date"])
    passes = pd.DataFrame({"row": np.arange(len(lk)), "time": (day - day.min()).dt.days + 6.5 / 24})
    return Sea(lk, passes, Split(cutoff=date(2027, 1, 1)), cfg)


def _found(sea, plan, n=30):
    night, quiet = np.ones((sea.n_days, 96), bool), sorted(sea.passes)[-8:]
    out = []
    for i in range(n):
        rng = np.random.default_rng(i)
        cell, added, _ = plant(sea, plan, quiet, night, 1, rng)
        out.append((cell, added, sea.verdict(cell, sea.test(cell, added, rng), plan["every_days"])))
    return out


def test_a_huge_plant_is_found(sea):
    assert np.mean([v["found"] for *_, v in _found(sea, {**VISIT, "boats": 20}, 10)]) > 0.9


@pytest.mark.slow
def test_nothing_is_found_at_the_chance_rate(sea):
    nothing = _found(sea, {**VISIT, "boats": 0}, 200)
    # chance: the excess threshold is redrawn, so a region near its bar can cross it; nothing else can change
    was, crossed = sea.base["flag"], []
    for seed in range(8):
        again = judge(sea.lk, sea.split, {**sea.cfg, "seed": seed})[2]
        new = again[again["flag"] & ~was & (again["kind"] == "excess")]
        crossed.append(set(new["region_id"]))
    chance = np.mean([sea.regions[cell] in c for cell, *_ in nothing for c in crossed])
    assert np.mean([v["found"] for *_, v in nothing]) == pytest.approx(chance, abs=0.1)
    assert not any(v[k] for *_, v in nothing for k in ("cluster", "burst", "recurrence"))


@pytest.mark.slow
def test_the_fast_path_answers_as_the_whole_engine(sea):
    """Middling plants, where the answer could go either way, against engine.judge on the same looks."""
    same = []
    for cell, added, fast in _found(sea, VISIT, 12):
        full = judge(sea.with_boats(added), sea.split, sea.cfg)[2]
        full = _records(full[full["region_id"] == sea.regions[cell]])
        theirs = sea.verdict(cell, full, 7)
        same.append(theirs["found"] == fast["found"])
        assert fast["score_over_threshold"] == pytest.approx(
            theirs["score_over_threshold"], rel=0.25
        )
    assert np.mean(same) >= 0.8


def test_an_engine_that_changed_is_refused(sea, monkeypatch):
    monkeypatch.setattr("validate.power.evidence.residual_llr", lambda *_: 1.0)
    with pytest.raises(ValueError, match="no longer repeats engine.judge"):
        sea._agrees_with_judge()


def test_every_scenario_is_asked_once():
    plans = [
        tuple(sorted(p.items())) for p in scenarios(load(io.CONFIG_PATH)[0]["validate"]["plants"])
    ]
    assert len({str(p) for p in plans}) == len(plans)


def test_the_table_says_which_plants_the_radar_data_cannot_hold():
    """GFW reports nothing within 1 km of shore, so a find there is not a find (#644)."""
    plants = pd.DataFrame(
        {"place": "quiet cove", "found": True, "radar_blind": [True, True, True, False]}
    )
    flags = [*KINDS, "period_right", "covered_without_plant"]
    counts = ["visits", "visits_seen", "boats_added", "cells_to_search", "score_over_threshold"]
    plants = plants.assign(**dict.fromkeys(flags, False), **dict.fromkeys(counts, 1.0))
    assert summary(plants, ["place"])["radar_blind"].tolist() == [0.75]

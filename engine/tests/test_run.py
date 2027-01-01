"""The whole engine: the evidence table's known answers, then a simulated season from stage files to stage files."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

import engine
from core import io
from core.config import load
from core.grid import FINE, centroid
from core.schemas import check
from core.split import Split
from engine import _regions, evidence, layers, run
from sim.worlds import known_plus_residual, planted_regions, recurring_burst

PERIODS, WINDOWS = [7.0, 14.77, 29.53], [3, 5]


def _table(w, expected, per_region_year, seed=0):
    rng = np.random.default_rng(seed)
    out = evidence.table(
        w.looks, w.truth["regions"], expected, PERIODS, WINDOWS, per_region_year, 999, rng, 20
    )
    return check("engine/evidence", out)


def test_false_alarms_stay_within_the_yearly_budget():
    """Null worlds of one year with a budget of 0.15 per region: each of the 4 tests flags about 4% of 200."""
    flags = []
    for seed in range(10):
        w = recurring_burst(seed, n_regions=20, n_days=365, extra=0.0, period_days=None)
        mu = pd.DataFrame({"mu_known": w.truth["mu"], "mu_residual": 0.0})
        flags.append(_table(w, mu, 0.15, seed))
    rate = pd.concat(flags).groupby("kind")["flag"].mean()
    assert set(rate.index) == set(evidence.KINDS)
    assert (rate <= 0.09).all()


def test_regions_do_not_depend_on_the_detections_they_are_tested_on():
    w = known_plus_residual(0, n_days=365, beta=0.05, hotspot_rate=0.5)
    shuffled = w.looks.assign(y=w.looks["y"].sample(frac=1, random_state=1).to_numpy())
    assert _regions(w.looks, 4, 0).equals(_regions(shuffled, 4, 0))


def test_regions_are_even_blocks_whatever_the_traffic():
    """20 x 20 cells in 16 regions of 25 on average. One cell with a hundred times the AIS hours, as a port has, used to
    bend the regions around it (#595)."""
    lk = planted_regions(0, n_regions=6, side=20).looks
    got = _regions(lk, 16, 0)
    port = lk["ais_hours"].where(lk["cell_id"] != got.index[210], lk["ais_hours"] * 100)
    assert got.equals(_regions(lk.assign(ais_hours=port), 16, 0))
    assert got.nunique() == 16 and got.value_counts().between(10, 50).all()
    xy = np.array([centroid(c) for c in got.index])
    width = pd.DataFrame(xy, index=got.index).groupby(got).agg(np.ptp).max(axis=1)
    assert (width <= 10 * FINE).all()  # no region reaches further than half the sea


def test_the_hotspot_region_is_flagged_and_the_busy_ground_is_not():
    """The whole chain after the looks: a hotspot beside a busy AIS ground stands out against the sea's average."""
    w = known_plus_residual(0, n_days=730, beta=0.05, hotspot_rate=0.5)
    split = Split(cutoff=date(2027, 1, 1))
    model = layers.fit(w.looks, w.truth["regions"], split, 0.9, prior_rate=0.5)
    out = _table(w, layers.expected(model, w.looks, w.truth["regions"]), 0.01)
    excess = out[out["kind"] == "excess"].set_index("region_id")["flag"]
    assert excess["hotspot"] and not excess.drop("hotspot").any()


def test_a_planted_burst_gets_its_own_dates():
    w = recurring_burst(0, n_regions=2, n_days=100, extra=0.0, period_days=None)
    mu = pd.DataFrame({"mu_known": w.truth["mu"], "mu_residual": 0.0})
    first = sorted(w.looks["date"].unique())[20]
    region = w.looks["cell_id"].map(w.truth["regions"])
    hit = (region == region.iloc[0]) & (w.looks["date"] == first)
    w.looks.loc[hit, "y"] += 50
    out = _table(w, mu, 0.5).set_index(["region_id", "kind"]).loc[(region.iloc[0], "burst")]
    assert pd.Timestamp(out["start_date"]) == pd.Timestamp(first) and out["window_days"] == 1


def test_clumpy_traffic_raises_its_own_thresholds():
    """#559 inside the table: boats in groups, the same expectation, so the bars must go up."""
    w = recurring_burst(0, n_regions=10, n_days=365, extra=0.0, period_days=None)
    mu = pd.DataFrame({"mu_known": w.truth["mu"], "mu_residual": 0.0})
    plain = _table(w, mu, 0.15).set_index("kind")["threshold"]
    drawn = np.random.default_rng(1).gamma(w.truth["mu"] / 3, 3)
    w.looks["y"] = np.random.default_rng(2).poisson(drawn).astype(float)
    clumpy = _table(w, mu, 0.15).set_index("kind")["threshold"]
    for kind in ("excess", "burst", "recurrence"):
        assert clumpy[kind].mean() > 1.5 * plain[kind].mean(), kind


def test_too_few_redraws_for_the_budget_fail_loudly():
    w = recurring_burst(0, n_regions=2, n_days=365, extra=0.0, period_days=None)
    mu = pd.DataFrame({"mu_known": w.truth["mu"], "mu_residual": 0.0})
    with pytest.raises(ValueError, match="cannot resolve"):
        _table(w, mu, 1e-4)


def test_an_undecided_config_value_fails_before_any_work(roots):
    text = io.CONFIG_PATH.read_text()
    io.CONFIG_PATH.write_text(text.replace("  n_regions: 40 ", "  n_regions: null "))
    with pytest.raises(ValueError, match="n_regions"):
        run(Split(cutoff=date(2026, 11, 1)))


def test_the_map_uses_the_prior_learned_from_all_cells(roots, monkeypatch):
    """The maps `run` writes hold about as many boats as radar saw. With a set prior of 0.5 boats a look they hold several
    times as many on real data (#629), because most cells are nearly empty."""
    w = known_plus_residual(0, n_days=60, beta=0.05, hotspot_rate=0.01)
    lk = w.looks.assign(y=0.0)
    lk.loc[lk.index[::100], "y"] = 1.0
    kept = {}
    monkeypatch.setattr(engine.looks, "with_detections", lambda split: (lk, None))
    monkeypatch.setattr(engine.sightings, "build", lambda *a: pd.DataFrame({"matched": []}))
    monkeypatch.setattr(io, "read_provenance", lambda name: "simulated")
    monkeypatch.setattr(io, "write_stage", lambda name, frame, source: kept.update({name: frame}))
    monkeypatch.setattr(engine, "judge", _judge_without_evidence)
    run(Split(cutoff=date(2027, 1, 1)))
    grid = kept["engine/maps"].query("season == 'all'").set_index("cell_id")
    seen = (lk["exposure"] * lk["p_detect"]).groupby(lk["cell_id"]).sum()
    boats = ((grid["known_rate"] + grid["residual_rate"]) * seen).sum()
    assert boats == pytest.approx(lk["y"].sum(), rel=0.3)


def _judge_without_evidence(lk, split, cfg):
    region = _regions(lk, 4, cfg["seed"])
    model = layers.fit(lk, region, split, cfg["interval"], 0.5)
    return region, {"all": model}, pd.DataFrame({"view": ["all"], "flag": [False]})


@pytest.mark.slow
def test_a_simulated_season_runs_end_to_end(roots):
    from sim.tests.season import simulate
    from validate.detect_prob import _report

    text = (
        io.CONFIG_PATH.read_text()
    )  # one short season: a yearly budget this small needs more redraws
    io.CONFIG_PATH.write_text(text.replace("null_shuffles: 999", "null_shuffles: 2999"))
    cfg = load(io.CONFIG_PATH)[0]
    simulate(cfg, cfg["seed"])
    cutoff = date.fromisoformat(json.loads(_report().read_text())["cutoff"])
    run(Split(cutoff=cutoff))
    looks, region = io.read_stage("engine/looks"), io.read_stage("engine/regions")
    grid, found = io.read_stage("engine/maps"), io.read_stage("engine/evidence")
    assert io.read_provenance("engine/maps") == "simulated"
    assert region["region_id"].nunique() == cfg["engine"]["n_regions"]
    assert len(grid) == 5 * looks["cell_id"].nunique()
    assert len(found) == len(evidence.KINDS) * cfg["engine"]["n_regions"]
    assert pd.to_datetime(looks["date"]).max() < pd.Timestamp(cutoff)
    seen = io.read_stage("engine/sightings").groupby(["cell_id", "date"])["weight"].sum()
    y = looks.set_index(["cell_id", "date"])["y"]
    assert np.allclose(seen.reindex(y.index, fill_value=0.0), y) and seen.sum() > 0
    assert len(io.read_stage("engine/places")) == looks["cell_id"].nunique()
    assert len(io.read_stage("engine/findings")) == found["flag"].sum()
    assert len(io.read_stage("engine/forecast")) == 7 * looks["cell_id"].nunique()
    known = grid[(grid["season"] == "all") & (grid["known_rate"] > 0)]
    assert len(
        known
    )  # the simulator's ships now show up on radar (#558), so the known layer has work to do

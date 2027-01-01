"""R3: the site model's features are the trainer's weekly agent scores, per site, from observed cells only."""

import shutil

import numpy as np
import pandas as pd
import pytest

from core import io
from core.config import load
from fuse.features import AGENTS, site_features, weekly_scores
from sim.tests.season import simulate


@pytest.fixture(scope="module")
def season(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("feat")
    mp = pytest.MonkeyPatch()
    mp.setenv("NARCO_DATA", str(tmp / "data"))
    cfg = tmp / "config.yaml"
    shutil.copy(io.ROOT / "config.yaml", cfg)
    mp.setattr(io, "CONFIG_PATH", cfg)
    simulate(load(cfg)[0], 20261127)
    yield (
        io.read_stage("aggregate/observed"),
        io.read_stage("forecast/expected"),
        io.read_snapshot()["T"],
    )
    mp.undo()


def test_site_features_are_the_agents_in_order_from_the_latest_observed_week(season):
    obs, exp, T = season
    w = weekly_scores(obs, exp)
    cells = w["cell_id"].drop_duplicates().iloc[:5].tolist()
    sites = pd.DataFrame({"site_id": [*cells, "2000_9999_9999"]}, index=range(10, 16))
    f = site_features(sites, obs, exp, T)
    assert list(f.columns) == list(AGENTS) and list(f.index) == list(sites.index)
    assert np.isfinite(f.iloc[:5].to_numpy()).all()  # observed cells have every score
    assert f.iloc[5].isna().all()  # a never-observed cell is unknown, never zero (principle 4)
    last = w[w["cell_id"] == cells[0]].sort_values("date").iloc[-1]
    assert f.iloc[0].to_numpy() == pytest.approx(last[list(AGENTS)].to_numpy(float))


def test_site_features_ignore_weeks_after_T(season):
    obs, exp, _ = season
    w = weekly_scores(obs, exp)
    early = pd.Timestamp(w["date"].min())
    cell = w.loc[w["date"] > early, "cell_id"].iloc[0]
    f = site_features(pd.DataFrame({"site_id": [cell]}), obs, exp, early.date())
    first = w[(w["cell_id"] == cell) & (w["date"] <= early)]
    assert (
        f.iloc[0].isna().all()
        if first.empty
        else f.iloc[0]["oe"] == pytest.approx(first["oe"].iloc[-1])
    )


def test_weekly_scores_use_the_live_forecast_only(season):
    """#172/#198: only fold == 0 is the live forecast. A backtest fold or a row with no fold must not add a
    second mu for the same cell-day (it would double the weekly expected count)."""
    obs, exp, _ = season
    live = exp[exp["fold"] == 0]
    extra = pd.concat(
        [
            live.assign(fold=pd.array([1] * len(live), dtype="Int64"), mu=live["mu"] * 50),
            live.assign(fold=pd.array([None] * len(live), dtype="Int64"), mu=live["mu"] * 50),
        ]
    )
    base = weekly_scores(obs, live)
    noisy = weekly_scores(obs, pd.concat([live, extra], ignore_index=True))
    pd.testing.assert_frame_equal(base.reset_index(drop=True), noisy.reset_index(drop=True))


def test_trainer_scores_equal_the_detectors_on_the_same_input(season):
    """#438: the trainer's agent scores are the detectors' statistics (core.stats, P6 config) on the same
    cell-weeks: mid-p and CUSUM with phi, Gi* the detectors' own weekly gi_z of the daily rows."""
    from detectors import cusum, gi_star, tail_pmid
    from detectors._common import PARAMS
    from detectors.scores import _weekly_gi

    obs, exp, _ = season
    ev = "dark_small"  # one event type: the detectors score each type alone, the trainer sums a cell's types
    obs, exp = obs[obs["event_type"] == ev], exp[exp["event_type"] == ev]
    w = weekly_scores(obs, exp)
    key = ["cell_id", "date", "event_type"]
    seen = obs[(obs["level"] == 2000) & (obs["exposure"] > 0)]
    m = seen.merge(exp.loc[exp["fold"] == 0, [*key, "mu", "phi"]], on=key)
    m["week"] = pd.to_datetime(m["date"]).dt.to_period("W-SUN").dt.end_time.dt.normalize()
    wk = (
        m.groupby(["cell_id", "week"], as_index=False)
        .agg(count=("count", "sum"), mu=("mu", "sum"), phi=("phi", "max"))
        .rename(columns={"week": "date"})
        .sort_values(["cell_id", "date"], ignore_index=True)
    )
    assert len(wk) == len(w) > 0
    assert np.allclose(10 ** -w["midp"], tail_pmid(wk["count"], wk["mu"], wk["phi"]))
    h = PARAMS["cusum_h_week"]  # the weekly reset level, not the daily cusum_h
    cus = np.concatenate(
        [cusum(g["count"], g["mu"], g["phi"], h=h) for _, g in wk.groupby("cell_id", sort=True)]
    )
    assert np.allclose(w["cusum"], cus)
    for d, g in wk.groupby("date"):
        assert np.allclose(w.loc[w["date"] == d, "gi"], gi_star(g["count"], g["mu"], g["cell_id"]))
    gi_daily = pd.Series(_weekly_gi(m), index=pd.MultiIndex.from_frame(m[["cell_id", "week"]]))
    gi_daily = gi_daily.groupby(level=[0, 1]).first()
    assert np.allclose(
        w.set_index(["cell_id", "date"])["gi"], gi_daily.loc[list(zip(w["cell_id"], w["date"]))]
    )

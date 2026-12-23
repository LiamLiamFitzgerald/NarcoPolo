"""Simulator tests for the three statistical detectors (issue 54)."""

import shutil
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from core import io
from core.config import load
from core.grid import cell_id
from detectors import bh, cusum, gi_star, tail_pmid
from detectors._common import PARAMS
from sim.tests.season import simulate

KEY = ["cell_id", "date", "event_type"]


def _alarm_rate(series, h, rho=PARAMS["cusum_rho"]) -> float:
    """CUSUM alarms per observed cell-quarter (91 days) over `series`, a list of one cell's (C, mu, phi) in date
    order, NaN C = unobserved day."""
    alarms = days = 0
    for C, mu, phi in series:
        alarms += int((cusum(C, mu, phi, rho, h) > h).sum())
        days += int(np.isfinite(np.asarray(C, float)).sum())
    return alarms / days * 91 if days else 0.0


def _calibrate_h(
    series, target=PARAMS["cusum_alarms_per_quarter"], rho=PARAMS["cusum_rho"]
) -> float:
    """Smallest h whose alarm rate on null-regime series is <= `target` alarms per cell-quarter (D2).
    Candidates are the S values the series reach without resets; the rate
    falls with h (not strictly, because of resets), so this is a bisection over them."""
    S = [cusum(C, mu, phi, rho, np.inf) for C, mu, phi in series]
    cand = np.unique(np.concatenate([s[s > 0] for s in S] + [np.zeros(1)]))
    lo, hi = (
        0,
        len(cand) - 1,
    )  # the largest S never alarms (alarm = S > h), so hi always meets the target
    while lo < hi:
        mid = (lo + hi) // 2
        if _alarm_rate(series, cand[mid], rho) <= target:
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


@pytest.fixture(scope="module")
def sim_data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p6s")
    mp = pytest.MonkeyPatch()
    mp.setenv("NARCO_DATA", str(tmp / "data"))
    cfg = tmp / "config.yaml"
    shutil.copy(io.ROOT / "config.yaml", cfg)
    mp.setattr(io, "CONFIG_PATH", cfg)
    simulate(load(cfg)[0], 20261127)
    yield load(cfg)[0]
    mp.undo()


def test_wrappers_pass_the_p6_config_values_to_core_stats():
    from core import stats as cs

    rng = np.random.default_rng(0)
    p, C = rng.uniform(size=30), rng.poisson(1.5, 30).astype(float)
    mu, phi = np.full(30, 1.0), np.full(30, 1.5)
    assert np.array_equal(bh(p), cs.bh(p, PARAMS["fdr_q"]))
    assert np.array_equal(
        cusum(C, mu, phi), cs.cusum(C, mu, phi, PARAMS["cusum_rho"], PARAMS["cusum_h"])
    )
    cells = [cell_id(ix, iy, 2000) for ix in range(6) for iy in range(5)]
    assert np.array_equal(gi_star(C, mu, cells), cs.gi_star(C, mu, cells, PARAMS["gi_band_m"]))
    assert tail_pmid is cs.tail_pmid


def test_cusum_alarms_about_once_a_quarter_on_quiet_simulator_cells(sim_data):
    obs = io.read_stage("aggregate/observed")
    m = obs[obs["exposure"] > 0].merge(io.read_stage("forecast/expected"), on=KEY)
    quiet = m[(m["event_type"] == "slowdown") & (m["mu"] == sim_data["sim"]["slowdown_rate_cold"])]
    alarms = 0
    for _, g in quiet.sort_values("date").groupby("cell_id"):
        S = cusum(g["count"].to_numpy(), g["mu"].to_numpy(), g["phi"].to_numpy())
        alarms += int((S > PARAMS["cusum_h"]).sum())
    per_quarter = alarms / len(quiet) * 91
    assert 0.5 <= per_quarter <= 1.5


def test_run_cells_scores_only_observed_rows_in_the_evaluation_window(sim_data):
    import detectors

    detectors.run()
    cells = io.read_stage("fuse/cells")
    obs = io.read_stage("aggregate/observed")
    T = io.read_snapshot()["T"]
    start = T - timedelta(days=T.weekday() + 21)
    d = pd.to_datetime(cells["date"])
    assert d.min() >= pd.Timestamp(start) and d.max() <= pd.Timestamp(T)
    seen = obs[obs["exposure"] > 0][KEY].astype(str)
    assert len(cells) > 0 and cells[KEY].astype(str).merge(seen).shape[0] == len(cells)
    assert np.array_equal(cells["bh_flag"], bh(cells["p_mid"]))  # BH once over the whole window
    week = pd.to_datetime(cells["date"]).dt.isocalendar().week
    assert (
        cells.groupby(["event_type", "cell_id", week])["gi_z"].nunique() == 1
    ).all()  # a day gets its week's z


@pytest.mark.slow
def test_cusum_h_is_calibrated_on_a_null_simulator_run(tmp_path, monkeypatch):
    # D2: on a null run (no drops), the configured h gives about the target false-alarm rate, and _calibrate_h
    # returns an h that meets the target while a slightly smaller one does not
    monkeypatch.setenv("NARCO_DATA", str(tmp_path / "data"))
    cfg = tmp_path / "config.yaml"
    shutil.copy(io.ROOT / "config.yaml", cfg)
    monkeypatch.setattr(io, "CONFIG_PATH", cfg)
    simulate(load(cfg)[0], 1, regime="null")
    obs = io.read_stage("aggregate/observed")
    m = obs[obs["exposure"] > 0].merge(io.read_stage("forecast/expected"), on=KEY)
    series = [
        (g["count"].to_numpy(), g["mu"].to_numpy(), g["phi"].to_numpy())
        for _, g in m.sort_values("date").groupby(["event_type", "cell_id"])
    ]
    target = PARAMS["cusum_alarms_per_quarter"]
    h = _calibrate_h(series, target)
    assert _alarm_rate(series, h) <= target < _alarm_rate(series, h * 0.9)
    assert _alarm_rate(series, PARAMS["cusum_h"]) == pytest.approx(target, rel=0.1)


def test_first_calm_after_storm_per_cell_day():
    from detectors.scores import _first_calm_after_storm

    t = pd.to_datetime(
        [
            "2026-01-01 06:00",
            "2026-01-02 06:00",
            "2026-01-03 06:00",
            "2026-01-04 06:00",
            "2026-01-01 06:00",
        ],
        utc=True,
    )
    exp = pd.DataFrame(
        {
            "cell_id": ["a", "a", "a", "a", "b"],
            "time_utc": t,
            "covered_frac": [1.0, 1.0, 1.0, 1.0, 1.0],
            "calm": [False, True, True, True, True],
            "post_storm": pd.array([True, True, True, False, None], dtype="boolean"),
        }
    )
    m = pd.DataFrame(
        {
            "cell_id": ["a", "a", "a", "a", "b", "b"],
            "date": pd.to_datetime(
                ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-01", "2026-01-05"]
            ),
        }
    )
    got = _first_calm_after_storm(m, exp)
    # storm pass (not calm) 0; first calm post-storm pass 1; second one 0; calm, no storm 0; unknown NaN; no pass NaN
    assert np.array_equal(got, [0, 1, 0, 0, np.nan, np.nan], equal_nan=True)


def test_run_cells_reads_post_storm_into_context(sim_data):
    from detectors.scores import _first_calm_after_storm

    exp = io.read_stage("coverage/exposure")
    obs = io.read_stage("aggregate/observed")
    m = obs[(obs["exposure"] > 0) & (obs["event_type"] == "dark_small")]
    f = _first_calm_after_storm(m, exp)
    assert np.isfinite(
        f
    ).any()  # the simulator writes post_storm, so the fact is known on some days


@pytest.mark.slow
def test_score_cells_is_the_pure_core_of_run_cells(
    tmp_path, monkeypatch
):  # #177: the null test calls it
    import shutil

    from core import io
    from core.config import load
    from detectors import score_cells
    from sim.tests.season import simulate

    monkeypatch.setenv("NARCO_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NARCO_RAW", str(tmp_path / "raw"))
    cfg = tmp_path / "config.yaml"
    shutil.copy(io.ROOT / "config.yaml", cfg)
    monkeypatch.setattr(io, "CONFIG_PATH", cfg)
    simulate(load(cfg)[0], 7)
    frames = [
        io.read_stage(n)
        for n in ("aggregate/observed", "forecast/expected", "reference/cells", "match/events")
    ]
    a = score_cells(*frames, T=io.read_snapshot()["T"])
    b = score_cells(*frames, T=io.read_snapshot()["T"])
    assert len(a) and a.equals(b) and {"U", "agreement", "y", "y_week"} <= set(a.columns)

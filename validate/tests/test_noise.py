"""The noise test's own known answers: each scramble keeps what it says it keeps, and the engine stays in budget."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from core import io
from core.config import load
from core.split import Split
from sim.worlds import known_plus_residual, small_hotspot
from validate.noise import flat_expectation, noise_test, rates, rise, scramble, target_rate

SPLIT = Split(cutoff=date(2027, 1, 1))
MOVED = date(2026, 7, 1)


@pytest.fixture
def cfg():
    """12 regions and a budget of 5% per kind over one year, so a few seas are enough to measure it."""
    out = load(io.CONFIG_PATH)[0]
    changed = {"n_regions": 12, "false_alarms_per_region_year": 0.2, "null_shuffles": 199}
    return {**out, "engine": {**out["engine"], **changed}}


def _whole_days(n_days=120):
    """A 6 x 6 sea where every cell is looked at every day, with a group of 3 neighbouring boats every tenth day."""
    w = small_hotspot(0, side=6, n_days=60, normal=0.0, extra=0.0)
    days = pd.date_range("2025-01-01", periods=n_days).date
    lk = pd.MultiIndex.from_product([days, w.cells["cell_id"]], names=["date", "cell_id"])
    lk = lk.to_frame(index=False).assign(exposure=1.0, p_detect=1.0, y=0.0, ais_hours=0.1)
    group = lk["cell_id"].isin(w.cells["cell_id"].iloc[[14, 15, 21]])
    lk.loc[group & lk["date"].isin(days[::10]), "y"] = 1.0
    return lk


def test_poisson_and_clumps_flatten_the_sea_and_clumps_keep_the_groups(cfg):
    lk = _whole_days()
    mu = flat_expectation(lk, SPLIT, cfg)
    assert mu.sum() == pytest.approx(lk["y"].sum(), rel=0.1) and np.ptp(mu) == pytest.approx(0)
    rng = np.random.default_rng(0)
    spread = {}
    for null in ("poisson", "clumps"):
        y = np.array([scramble(null, lk, mu, rng, MOVED)["y"] for _ in range(300)])
        assert y.sum(axis=1).mean() == pytest.approx(
            lk["y"].sum(), rel=0.25
        )  # groups lose boats at the edge
        per_day = y.reshape(300, 120, 36).sum(axis=2)
        spread[null] = per_day.var() / per_day.mean()
    assert spread["poisson"] == pytest.approx(1, abs=0.1)
    assert spread["clumps"] > 2  # groups of 3 give 3, less the boats lost at the edge


def test_swapped_days_stay_whole_and_only_go_where_the_same_cells_were_looked_at():
    lk = _whole_days()
    late = lk["date"] >= date(2025, 3, 1)
    lk = lk[~late | (lk.groupby("date").cumcount() < 24)]  # later days miss a third of the cells
    out = scramble("days", lk, np.empty(0), np.random.default_rng(0), MOVED)

    def days(f):
        return f.pivot(index="date", columns="cell_id", values="y")

    old, new = days(lk), days(out)
    assert new.notna().equals(old.notna())  # the same looks
    assert not new.equals(old)
    assert sorted(new.sum(axis=1)) == sorted(old.sum(axis=1))  # busy days stay whole
    assert new.sum().equals(old.sum())  # each cell keeps its total


def test_the_step_is_measured_against_last_year_and_put_in_each_view(cfg):
    """#648: three times as many boats every summer, and from July 2026 a planted 1.5 times more with AIS and 2 times
    without. Only the planted rises come back, and the scramble holds them on top of the sea's own season."""
    lk = pd.concat([_whole_days()] * 6, ignore_index=True)
    days = pd.date_range("2025-01-01", periods=720)
    lk["date"] = np.repeat(days.date, 36)
    day = pd.to_datetime(lk["date"])
    after, summer = (day >= pd.Timestamp(MOVED)).to_numpy(), day.dt.month.between(7, 12).to_numpy()
    season = np.where(summer, 3.0, 1.0)
    dark, ais = season * np.where(after, 2.0, 1.0), season * np.where(after, 1.5, 1.0)
    lk = lk.assign(y=dark + ais, y_no_ais=dark)
    mu = flat_expectation(lk, SPLIT, cfg)
    assert rise(lk["y_no_ais"], mu, day, MOVED) == pytest.approx(2)
    assert rise(lk["y"] - lk["y_no_ais"], mu, day, MOVED) == pytest.approx(1.5)
    out = scramble("step", lk, mu, np.random.default_rng(0), MOVED)
    for y, planted, total in ((out["y_no_ais"], 2, dark), (out["y"] - out["y_no_ais"], 1.5, ais)):
        per = y / mu  # the season every place shares is part of what is expected (#591)
        assert per[after].mean() / per[~after].mean() == pytest.approx(planted, rel=0.05)
        assert y.sum() == pytest.approx(total.sum(), rel=0.02)
        assert per[~after & summer].mean() == pytest.approx(per[~after & ~summer].mean(), rel=0.05)
    with pytest.raises(ValueError, match="no step"):
        rise(lk["y"], mu, day, date(2028, 1, 1))


@pytest.mark.slow
def test_the_engine_stays_in_budget_on_noise_and_groups_of_boats_break_it(cfg):
    """A sea with a real hotspot, scrambled flat: every kind flags at most its 5% (plus 3 standard errors of 960). It
    fails if regions are drawn from the detections (#565). The same sea with every boat turned into a group of 4 must
    raise more, or the clumpy scramble could not show that Poisson is too narrow (#559)."""
    lk = known_plus_residual(0, n_days=365, beta=0.05, hotspot_rate=0.5).looks
    target = target_rate(lk, cfg)
    assert target == pytest.approx(0.04, abs=0.002)  # five tests share the budget (#592)
    calm = rates(noise_test(lk, SPLIT, cfg, "poisson", 80, 0), target)
    assert (calm["size"] == 960).all()
    assert (calm["rate"] <= target + 3 * np.sqrt(target * (1 - target) / 960)).all(), calm
    grouped = lk.assign(y=4 * lk["y"])
    clumpy = rates(noise_test(grouped, SPLIT, cfg, "clumps", 10, 0), target)
    assert (clumpy["lo"] > target).any(), clumpy

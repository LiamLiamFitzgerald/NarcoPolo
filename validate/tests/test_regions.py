"""Known answers for the per-region false-alarm table (#615): a planted wrong normal stands out, a quiet sea keeps to its budget."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from core import io
from core.config import load
from core.split import Split
from sim.worlds import START, known_plus_residual
from validate.noise import flat_expectation, scramble
from validate.regions import beside, judge_ahead, per_region, replay, successive

RATE = 0.05


@pytest.fixture
def cfg():
    out = load(io.CONFIG_PATH)[0]
    return {**out, "engine": {**out["engine"], "null_shuffles": 199, "null_finer": 1}}


@pytest.fixture(scope="module")
def world():
    return known_plus_residual(0, n_days=730, beta=0.05, hotspot_rate=1.0)


def test_periods_follow_each_other_and_a_year_comes_first(world):
    splits = successive(world.looks, 4)
    assert splits[0].cutoff >= START + timedelta(days=360)
    tests = [s.test(world.looks) for s in splits]
    for s, before, after in zip(splits[1:], tests, tests[1:], strict=False):
        assert max(before["date"]) < s.cutoff <= min(after["date"])
    assert max(tests[-1]["date"]) >= max(world.looks["date"]) - timedelta(days=7)


def test_only_the_region_with_the_wrong_normal_stands_out(world, cfg):
    """The sea's average is no normal for the hotspot, so it flags in every period; the same sea scrambled flat keeps
    to the 5%."""
    regions, splits = world.truth["regions"], successive(world.looks, 4)
    found = replay(world.looks, regions, splits, cfg, RATE)
    real = per_region(found, regions, RATE)
    assert real["tests"].tolist() == [20] * 4
    assert real["expected"].tolist() == [1] * 4
    assert real.loc["hotspot", "excess"] == 4 and real.loc["hotspot", "periods"] == 4

    mu = flat_expectation(world.looks, Split(date(2027, 1, 1)), cfg)
    calm = []
    for run in range(10):
        sea = scramble("poisson", world.looks, mu, np.random.default_rng(run), date(2026, 7, 1))
        calm.append(replay(sea, regions, splits, {**cfg, "seed": run}, RATE))
    flags = pd.concat(calm)["flag"]
    worst = [per_region(c, regions, RATE)["flags"].max() for c in calm]
    table = beside(real, [per_region(c, regions, RATE) for c in calm])
    assert table["chance"].drop("hotspot").min() > table.loc["hotspot", "chance"]
    assert table.loc["hotspot", "chance"] == (1 + sum(w >= 4 for w in worst)) / 11
    assert table["calm"].mean() == pytest.approx(flags.sum() / 40)
    assert len(flags) == 800
    assert flags.mean() <= RATE + 3 * np.sqrt(RATE * (1 - RATE) / 800)


def test_flags_are_counted_per_region_and_period(world, cfg):
    regions, splits = world.truth["regions"], successive(world.looks, 4)
    found = judge_ahead(world.looks, regions, splits[0], cfg, RATE)
    four = pd.concat([found.assign(cutoff=s.cutoff, flag=False) for s in splits])
    quiet = four["region_id"] == "quiet_a"
    once = four.assign(flag=quiet & (four["cutoff"] == splits[0].cutoff))
    out = per_region(once, regions, RATE)
    assert out.loc["quiet_a", "flags"] == 5 and out.loc["quiet_a", "periods"] == 1
    assert (
        out["flags"].sum() == 5 and out["boats"].sum() == 4 * splits[0].test(world.looks)["y"].sum()
    )


def test_the_normal_never_sees_the_days_it_is_judged_on(world, cfg):
    """Boats after the period change nothing, and twice as many everywhere from the cutoff on is one factor, not flags."""
    regions, split = world.truth["regions"], successive(world.looks, 4)[1]
    lk, day = world.looks, pd.to_datetime(world.looks["date"])
    found = judge_ahead(lk, regions, split, cfg, RATE)
    end = pd.Timestamp(split.cutoff) + timedelta(days=split.embargo_days + split.test_days)
    later = lk.assign(y=lk["y"].where(day < end, 9.0))
    pd.testing.assert_frame_equal(found, judge_ahead(later, regions, split, cfg, RATE))
    doubled = lk.assign(y=lk["y"].where(day < pd.Timestamp(split.cutoff), 2 * lk["y"]))
    twice = judge_ahead(doubled, regions, split, cfg, RATE)
    assert twice["lift"].iloc[0] >= 2 * found["lift"].iloc[0]  # the known layers stay as they were
    assert twice["normal"].sum() == pytest.approx(2 * found["normal"].sum())

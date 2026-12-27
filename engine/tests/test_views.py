"""Boats without AIS judged on their own beside the full view (#582): what each view finds, and one shared budget."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from core import io
from core.config import load
from core.schemas import check
from core.split import Split
from engine import evidence, judge
from sim.worlds import ais_and_dark
from validate.noise import noise_test, target_rate

SPLIT = Split(cutoff=date(2027, 1, 1))
YEARS = 2


@pytest.fixture
def cfg():
    """12 regions and a budget of 5% per test over two years with both views, so a few seas are enough.
    Without the yearly rhythm, whose 365 phases take most of the time."""
    out = load(io.CONFIG_PATH)[0]
    changed = {
        "n_regions": 12,
        "false_alarms_per_region_year": 0.2,
        "null_shuffles": 199,
        "null_finer": 1,
    }
    return {**out, "engine": {**out["engine"], **changed, "periods_days": [7, 14.77, 29.53]}}


def _world(seed, extra):
    return ais_and_dark(seed, side=12, n_days=730, with_ais=1.0, dark=0.05, extra=extra)


def test_a_hotspot_without_ais_hides_in_the_full_view_and_shows_in_its_own(cfg):
    """10 worlds, 3 cells with 0.3 extra boats a look among 1.0 with AIS. A region border can cut through the hotspot, so
    one flagged group per world has to touch it, not cover it."""
    found = dict.fromkeys(("all", "no_ais"), 0)
    for seed in range(10):
        w = _world(seed, extra=0.3)
        region, models, out = judge(w.looks, SPLIT, cfg)
        check("engine/evidence", out)
        assert list(models) == ["all", "no_ais"] and set(region.index) == set(w.cells["cell_id"])
        hit = out[out["flag"] & (out["kind"] == "cluster")]
        for view in found:
            groups = hit.loc[hit["view"] == view, "cells"]
            found[view] += any(set(g.split()) & w.truth["hot"] for g in groups)
    assert found["no_ais"] >= 9 and found["all"] <= 4, found


@pytest.mark.slow
def test_both_views_together_keep_to_one_budget(cfg):
    """Boats lose their AIS match at random and nothing is planted: 10 fresh seas and 10 scrambled ones, 240 regions.
    The flags of all 10 tests add up to at most the budget of 0.2 per region and year, plus 3 standard errors."""
    fresh = [judge(_world(s, 0.0).looks, SPLIT, cfg)[2] for s in range(10)]
    lk = _world(99, 0.3).looks  # a real hotspot, which the scramble has to spread out
    out = pd.concat([*fresh, noise_test(lk, SPLIT, cfg, "poisson", 10, 0)])
    regions = len(out) / 2 / len(evidence.KINDS)
    allowed = 0.2 * YEARS * regions
    assert regions == 240 and out["flag"].sum() <= allowed + 3 * np.sqrt(allowed)
    assert target_rate(lk, cfg) == pytest.approx(0.04, abs=0.001)


def test_each_view_gets_half_of_the_budget(cfg, monkeypatch):
    """Quick guard for the slow budget test above: what the views may spend adds up to the config's budget."""
    given, table = [], evidence.table

    def spy(*args):
        given.append(args[5])
        return table(*args)

    monkeypatch.setattr(evidence, "table", spy)
    judge(_world(0, 0.0).looks, SPLIT, cfg)
    assert given == pytest.approx([0.1, 0.1])


def test_without_a_match_flag_the_full_view_has_the_whole_budget(cfg):
    lk = _world(0, 0.0).looks.drop(columns="y_no_ais")
    _, models, out = judge(lk, SPLIT, cfg)
    assert list(models) == ["all"] and set(out["view"]) == {"all"}
    assert target_rate(lk, cfg) == pytest.approx(0.08, abs=0.001)


def test_a_threshold_from_few_redraws_still_keeps_its_rate():
    """With 999 redraws at 0.25%, the plain quantile lets 0.35% through: the largest redraws are a rough guide to the
    tail. Known answer: the k-th largest of n redraws is passed k / (n + 1) of the time."""
    rng = np.random.default_rng(0)
    drawn = rng.exponential(size=(20000, 999))
    passed = np.exp(-evidence.passed_by_chance(drawn, 0.0025)).mean()
    assert passed == pytest.approx(0.0025, rel=0.08)  # a little low, never high
    assert np.exp(-np.quantile(drawn, 0.9975, axis=-1)).mean() > 0.0033

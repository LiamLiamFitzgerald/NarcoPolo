"""Days on which the source matched no ship to AIS (#676)."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from core.split import Split
from engine import looks as module
from engine.looks import unmatched_days
from engine.tests.test_looks import START as START_OF_LOOKS
from engine.tests.test_looks import _gfw_boats

START = date(2026, 1, 1)


def _sea(seed: int, failed=(), dark_fleet=()):
    """400 days of about 7 boats, a third without AIS. Beside a broadcasting ship: 40% of matched boats and 12% of dark
    ones. On failed days nothing matches; on a dark-fleet day 9 boats without AIS sail far from any ship."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(400):
        for _ in range(max(6, rng.poisson(7)) if k in failed else rng.poisson(7)):
            ais = rng.random() > 0.31
            rows.append((k, ais and k not in failed, rng.random() < (0.4 if ais else 0.12)))
        if k in dark_fleet:
            rows = [r for r in rows if r[0] != k] + [(k, False, False)] * 9
    out = pd.DataFrame(rows, columns=["k", "matched", "beside"])
    out["date"] = [START + timedelta(days=int(k)) for k in out["k"]]
    return out


def test_failed_days_are_found_and_ordinary_ones_are_not():
    found = wrong = 0
    for seed in range(30):
        d = _sea(seed, failed=(50, 200, 201))
        got = {(x - START).days for x in unmatched_days(d, d["beside"].to_numpy(), 1)}
        found += len(got & {50, 200, 201})
        wrong += len(got - {50, 200, 201})
    assert found >= 75  # of 90; the rest had no ship beside a boat
    assert wrong <= 30  # at most the one a sea the setting allows


def test_a_day_of_truly_dark_boats_is_kept():
    for seed in range(20):
        d = _sea(seed, dark_fleet=(100,))
        assert START + timedelta(days=100) not in unmatched_days(d, d["beside"].to_numpy(), 1)


def test_unknown_matches_say_nothing():
    d = _sea(0).assign(matched=pd.Series([None] * len(_sea(0)), dtype="boolean"))
    assert unmatched_days(d, d["beside"].to_numpy(), 1) == []


def test_a_failed_day_leaves_the_view_without_ais_also_where_nothing_was_seen(roots, monkeypatch):
    """Both days leave it: the one with boats and one with none, which would otherwise count as "no dark boats"."""

    looks, hit = _gfw_boats(roots, [True, False, False])
    empty = looks.loc[~hit, "date"].iloc[5]
    failed = [looks.loc[hit, "date"].item(), empty]
    monkeypatch.setattr(module, "unmatched_days", lambda *_: failed)
    again, dets = module.with_detections(Split(cutoff=START_OF_LOOKS + timedelta(days=720)))
    out = again["date"].isin(failed)
    assert again["y"].tolist() == looks["y"].tolist()  # every boat still counts in the full view
    assert again["y_no_ais"].isna().tolist() == out.tolist() and out.sum() == 2
    assert dets.loc[dets["date"].isin(failed), "matched"].isna().all()

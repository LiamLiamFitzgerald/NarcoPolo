"""Boats that follow the moon, told apart from boats that follow the calendar (#589)."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from engine import findings, sky
from engine.evidence import Returns, passed_by_chance, table
from engine.tests.test_spell import SPOT, XY, _looks

PERIODS, WINDOWS, DARK = [7, 14, 14.77, 29.53, 30.44], [3, 5], 10
DATES = pd.Series(pd.date_range("2024-11-29", periods=600))
CLOCK = sky.moon_clock(DATES)
ON = {
    "moon": (CLOCK - 8) % sky.SYNODIC < 3,
    "spring tides": CLOCK % (sky.SYNODIC / 2) < 3,
    "day of the month": DATES.dt.day.isin([9, 10, 11]).to_numpy(),
}


def _named(on, boats: int, seas: int = 10, dark: int = DARK) -> list[float]:
    """Period named at the planted spot in each sea where it is found, at 1%. boats: each on its own look."""
    rng, out = np.random.default_rng(0), []
    for seed in range(seas):
        cell, day, y, mu = _looks(seed, rate=0.004)
        at = np.flatnonzero((cell == SPOT[0]) & on[day])
        np.add.at(y, rng.choice(at, min(boats, len(at)), replace=False), 1)
        test = Returns(XY, cell, day, PERIODS, WINDOWS, CLOCK[day], dark)
        r = test.best(y, mu)
        if r.llr > test.threshold(y, mu, 0.01, 199, rng) and SPOT[0] in r.cells:
            out.append(r.period_days)
    return out


@pytest.mark.slow
@pytest.mark.parametrize(
    "what, period", [("moon", 29.53), ("spring tides", 14.77), ("day of the month", 30.44)]
)
def test_a_visitor_is_named_by_what_it_follows(what, period):
    """The moon or the calendar month, 10 seas each, 8 boats in 3-day windows (16 for spring tides, twice as many
    windows)."""
    named = _named(ON[what], 16 if what == "spring tides" else 8)
    assert len(named) >= 7 and named.count(period) >= len(named) - 1, named


@pytest.mark.slow
def test_visitors_who_take_any_dark_night_need_the_new_moon_window():
    dark = np.abs(CLOCK - np.round(CLOCK / sky.SYNODIC) * sky.SYNODIC) < 4.5
    with_it, without = _named(dark, 14, 8), _named(dark, 14, 8, dark=0)
    assert set(with_it) == {29.53} and len(with_it) >= len(without) + 3, (with_it, without)


@pytest.mark.slow
def test_quiet_seas_keep_the_false_alarm_rate_with_the_moon():
    rng, flags = np.random.default_rng(1), 0
    for seed in range(80):
        cell, day, y, mu = _looks(seed)
        test = Returns(XY, cell, day, PERIODS, WINDOWS, CLOCK[day], DARK)
        flags += test.best(y, mu).llr > passed_by_chance(test.draws(y, mu, 199, rng), 0.05)
    assert flags <= 9  # 4 of 80 expected; 10 or more by chance: 1%


@pytest.mark.parametrize("period", [29.53, 14.77])
def test_the_table_counts_the_phase_from_a_true_new_moon(period):
    """One boat at one of four cells on the same day after every new moon, or every new and full moon, over a flat
    normal."""
    cells = ["2000_0_0", "2000_0_1", "2000_1_0", "2000_1_1"]
    lk = pd.MultiIndex.from_product([DATES, cells], names=["date", "cell_id"]).to_frame(index=False)
    there = (sky.moon_clock(lk["date"]) % (sky.lunar(period) or 0)).astype(int) == 8
    lk = lk.assign(exposure=1.0, p_detect=1.0, y=(there & (lk["cell_id"] == cells[0])) * 1.0)
    mu = pd.DataFrame({"mu_known": 0.01, "mu_residual": 0.0}, index=lk.index)
    regions = pd.Series("r0", index=cells)
    rng = np.random.default_rng(0)
    out = table(lk, regions, mu, PERIODS, WINDOWS, 0.1, 199, rng, 20, new_moon_days=DARK)
    row: Any = next(out[out["kind"] == "recurrence"].itertuples())
    assert row.flag and row.cells == cells[0] and row.period_days == period
    assert row.phase_days <= 8 < row.phase_days + row.window_days


@pytest.mark.parametrize(
    "period, phase, window, said",
    [
        (29.53, 24.53, 10, "around new moon"),
        (29.53, 13.0, 3, "around full moon"),
        (29.53, 6.0, 3, "around first quarter"),
        (29.53, 20.0, 5, "around last quarter"),
        (14.77, 1.0, 3, "around new and full moon"),
        (14.77, 6.0, 3, "around the half moons"),
    ],
)
def test_the_moon_is_said_in_words(period, phase, window, said):
    row = SimpleNamespace(period_days=period, phase_days=phase, window_days=window)
    assert findings._moon(row) == said

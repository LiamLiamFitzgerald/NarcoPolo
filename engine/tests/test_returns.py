"""Boats that come back to one spot (#687)."""

from math import ceil
from typing import Any

import numpy as np
import pytest

from engine.evidence import Returns, _deal_places, passed_by_chance
from engine.tests.test_spell import SPOT, XY, _looks

PERIODS, WINDOWS = [7.0, 14.0, 29.53], [3, 5]


def _by_hand(cell, day, y, mu, periods, windows) -> float:
    """The same score with no shortcuts: every centre, size, period, phase and window, cycle by cycle."""

    def llr(got, share, total):
        if got <= total * share:
            return 0.0
        rest = total - got
        return got * np.log(got / (total * share)) + (
            rest * np.log(rest / (total * (1 - share))) if rest else 0.0
        )

    best, share = 0.0, mu / mu.sum()
    spots = {tuple(range(len(XY)))}
    for centre in range(len(XY)):
        near = np.argsort(np.hypot(*(XY - XY[centre]).T), kind="stable")
        spots |= {tuple(sorted(near[:size])) for size in (1, 2, 4, 7, 12)}
    for spot in spots:
        here = np.isin(cell, spot)
        if y[here].sum() < 3:
            continue
        for period in periods:
            for window in windows:
                for phase in range(ceil(period)):
                    inside = here & ((np.floor(day % period) - phase) % ceil(period) < window)
                    cycle = np.floor((day - phase) / period)
                    seen = {c: y[inside & (cycle == c)].sum() for c in np.unique(cycle[inside])}
                    if sum(n > 0 for n in seen.values()) < 3:
                        continue
                    busiest = max(seen, key=lambda c: (seen[c], -c))
                    left = ~(inside & (cycle == busiest))
                    got, normal = y[inside & left].sum(), share[inside & left].sum()
                    if got > 1:
                        region = llr(got, normal / share[left].sum(), y[left].sum())
                        own = llr(got, normal / share[here & left].sum(), y[here & left].sum())
                        best = max(best, min(region, own))
    return best


def test_it_repeats_the_score_worked_out_by_hand():
    for seed in range(3):
        cell, day, y, mu = _looks(seed, rate=0.006)
        mu = mu * (1 + cell % 3)  # uneven, and cells miss some days
        keep = np.random.default_rng(seed).random(len(cell)) < 0.7
        cell, day, y, mu = cell[keep], day[keep], y[keep], mu[keep]
        y = y * np.random.default_rng(seed).integers(1, 4, len(y))  # several boats in one look
        got = Returns(XY, cell, day, [7.0, 29.53], [3]).best(y, mu).llr
        assert got == pytest.approx(_by_hand(cell, day, y, mu, [7.0, 29.53], [3])) and got > 0


@pytest.mark.parametrize("period, boats", [(7.0, 12), (14.0, 8), (29.53, 8)])
def test_a_visitor_to_one_spot_is_found_with_its_place_and_period(period, boats):
    """8 or 12 boats, each on its own return to one cell, among about 40 others spread over 49 cells. 20 seas at 1%. Folding the region as
    a whole, which the last spot does, finds at most a few."""
    rng, found, whole = np.random.default_rng(0), 0, 0
    for seed in range(20):
        cell, day, y, mu = _looks(seed, rate=0.004)
        returns: Any = np.flatnonzero((cell == SPOT[0]) & (np.floor(day % period) == 2))
        np.add.at(y, rng.choice(returns, min(boats, len(returns)), replace=False), 1)
        test = Returns(XY, cell, day, PERIODS, WINDOWS)
        r = test.best(y, mu)
        hit = r.llr > test.threshold(y, mu, 0.01, 299, rng) and SPOT[0] in r.cells
        found += hit and abs(r.period_days - period) < 0.5 and r.cycles >= 5 and len(r.cells) <= 12
        region = Returns(np.zeros((1, 2)), 0 * cell, day, PERIODS, WINDOWS)
        whole += region.best(y, mu).llr > region.threshold(y, mu, 0.01, 299, rng)
    assert found >= 14 and found >= whole + 8, (found, whole)


def test_steady_spots_and_quiet_seas_keep_the_false_alarm_rate():
    """120 seas at 5%. In half of them one spot holds a third of all boats, evenly over the two years."""
    rng, flags = np.random.default_rng(1), {False: 0, True: 0}
    for seed in range(120):
        cell, day, y, mu = _looks(seed)
        steady = seed % 2 == 1
        if steady:
            np.add.at(y, rng.choice(np.flatnonzero(cell == 24), 10), 1)
        test = Returns(XY, cell, day, PERIODS, WINDOWS)
        best = passed_by_chance(test.draws(y, mu, 199, rng), 0.05)
        flags[steady] += test.best(y, mu).llr > best  # pyright: ignore[reportArgumentType]
    assert flags[False] <= 8 and flags[True] <= 8, (
        flags
    )  # 3 of 60 expected; 8 or more by chance: 1%


def test_a_redraw_scores_as_the_same_boats_would_in_real_looks():
    """draws() deals boats one by one; best() counts them per look. Same boats, same score."""
    cell, day, y, mu = _looks(1, rate=0.01)
    test, total = Returns(XY, cell, day, PERIODS, WINDOWS), int(y.sum())
    dealt = _deal_places(test._share(mu)[0], total, 0.5, 60, np.random.default_rng(0))
    boats = np.array([np.bincount(row, minlength=len(test.looked))[test.row] for row in dealt])
    assert (boats > 1).any()
    scores = test.draws(y, mu, 60, np.random.default_rng(0), 0.5)
    assert scores == pytest.approx([test.best(b, mu).llr for b in boats])

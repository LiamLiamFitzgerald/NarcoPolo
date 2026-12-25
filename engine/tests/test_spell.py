"""A few boats at one spot within a few days or weeks (#592)."""

import numpy as np
import pytest

from engine.evidence import Visits, burst, burst_threshold, scan, scan_threshold

XY = np.array([(i * 2000.0, j * 2000.0) for i in range(7) for j in range(7)])
SPOT = [24, 25, 31, 32]  # 2 x 2 cells


def _looks(seed: int, rate: float = 0.002):
    """(cell, day, y, mu) of 49 cells looked at on 200 of 600 days: about 20 boats, spread evenly."""
    rng = np.random.default_rng(seed)
    days = np.sort(rng.choice(600, 200, replace=False))
    cell, day = (v.ravel() for v in np.meshgrid(np.arange(49), days))
    mu = np.full(len(cell), rate)
    return cell, day, rng.poisson(mu).astype(float), mu


def _by_hand(cell, day, y, mu) -> float:
    """The same score with no shortcuts: every centre, size, first day and length."""

    def llr(got, share, total):
        if got <= total * share:
            return 0.0
        rest = total - got
        return got * np.log(got / (total * share)) + (
            rest * np.log(rest / (total * (1 - share))) if rest else 0.0
        )

    best = 0.0
    for centre in range(len(XY)):
        near = np.argsort(np.hypot(*(XY - XY[centre]).T), kind="stable")
        for size in (1, 2, 4, 7, 12):
            here = np.isin(cell, near[:size])
            for first in np.unique(day[here & (y > 0)]):
                for length in 2 ** np.arange(8):
                    window = here & (day >= first) & (day < first + length)
                    got = y[window].sum()
                    if got > 1:
                        region = llr(got, mu[window].sum() / mu.sum(), y.sum())
                        own = llr(got, mu[window].sum() / mu[here].sum(), y[here].sum())
                        best = max(best, min(region, own))
    return best


def test_it_repeats_the_score_worked_out_by_hand():
    for seed in range(3):
        cell, day, y, mu = _looks(seed)
        mu = mu * (1 + cell % 3)  # uneven, and cells miss some days
        keep = np.random.default_rng(seed).random(len(cell)) < 0.7
        looks = cell[keep], day[keep], y[keep], mu[keep]
        got = Visits(XY, *looks[:2]).best(*looks[2:]).llr
        assert got == pytest.approx(_by_hand(*looks)) and got > 0


def test_a_few_visits_to_one_spot_are_found_and_dated_where_the_older_tests_miss_them():
    """5 boats in 2 x 2 cells within 20 days, among about 20 others in two years. All tests at 1%, 30 seas."""
    rng, (x, y_m) = np.random.default_rng(0), XY.T
    found = older = 0
    for seed in range(30):
        cell, day, y, mu = _looks(seed)
        where = np.flatnonzero(np.isin(cell, SPOT) & (day >= 300) & (day < 320))
        np.add.at(y, rng.choice(where, 5), 1)
        v = Visits(XY, cell, day)
        s = v.best(y, mu)
        there = set(s.cells) & set(SPOT) and s.start_day < 320 and s.start_day + s.length_days > 300
        found += bool(there) and s.llr > v.threshold(y, mu, 0.01, 299, rng)
        want = np.bincount(cell, mu) * y.sum() / mu.sum()
        older += (
            scan(x, y_m, np.bincount(cell, y), want).llr
            > scan_threshold(x, y_m, want, 0.01, 299, rng)
            or burst(day, y, mu).llr > burst_threshold(day, y, mu, 0.01, 299, rng)
        )  # fmt: skip
    assert found >= 25 and found >= older + 8, (found, older)


def test_a_spot_that_is_always_busy_is_no_spell_and_quiet_seas_keep_the_false_alarm_rate():
    """120 seas at 5%. In half of them one spot holds a third of all boats, evenly over the two years."""
    rng = np.random.default_rng(1)
    flags = {False: 0, True: 0}
    for seed in range(120):
        cell, day, y, mu = _looks(seed)
        steady = seed % 2 == 1
        if steady:
            np.add.at(y, rng.choice(np.flatnonzero(cell == 24), 10), 1)
        v = Visits(XY, cell, day)
        flags[steady] += v.best(y, mu).llr > v.threshold(y, mu, 0.05, 199, rng)
    assert flags[False] <= 8 and flags[True] <= 8, (
        flags
    )  # 3 of 60 expected; 8 or more by chance: 1%


def test_one_boat_is_no_spell_and_impossible_boats_fail_loudly():
    cell, day, y, mu = _looks(0)
    v, one = Visits(XY, cell, day), np.zeros(len(y))
    one[5] = 1
    assert v.best(one, mu).llr == 0 and not len(v.best(one, mu).cells)
    assert (
        v.best(0 * y, mu).llr == 0
        and v.threshold(0 * y, mu, 0.05, 99, np.random.default_rng(0)) == 0
    )
    with pytest.raises(ValueError, match="expected none"):
        v.best(one, np.where(one > 0, 0, mu))
    with pytest.raises(ValueError, match="expected nothing"):
        v.best(one, 0 * mu)

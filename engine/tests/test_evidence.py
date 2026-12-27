"""Layer 5 known-answer tests: residual excess and recurrence, thresholds from null worlds (spec "Toy results")."""

import numpy as np
import pytest

from engine.evidence import (
    Returns,
    _count_excess,
    _excess,
    against_chance,
    burst,
    burst_threshold,
    clumpiness,
    excess_chance,
    excess_threshold,
    passed_by_chance,
    residual_llr,
    scan,
    scan_threshold,
)
from sim.worlds import recurring_burst, small_hotspot

PERIODS = np.arange(5.0, 60.01, 1.0)  # a blind search: the planted period is not on the list
WINDOWS = [3.0, 5.0]


def _one_cell(days, periods, windows) -> Returns:
    return Returns(np.zeros((1, 2)), np.zeros(len(days), int), days, periods, windows)


def fold(days, y, mu, periods, windows):
    """The rhythm test on a region of a single cell: its days alone."""
    return _one_cell(days, periods, windows).best(y, mu)


def null_threshold(days, y, mu, periods, windows, rate, n, rng, clump=0.0) -> float:
    drawn = _one_cell(days, periods, windows).draws(y, mu, n, rng, clump)
    return float(passed_by_chance(drawn, rate))


def test_llr_is_zero_without_excess_and_a_clean_look_lowers_it():
    assert residual_llr([0, 1], [0.5, 0.5], [0.0, 0.0]) == 0.0
    y, mu = np.array([3, 2]), np.array([0.5, 0.5])
    with_clean = residual_llr(np.r_[y, 0], np.r_[mu, 0.9], np.zeros(3))
    assert with_clean < residual_llr(y, mu, np.zeros(2))


def test_llr_known_values_and_refuses_an_impossible_expectation():
    """One boat where 0.05 is expected is strong evidence; the same extra boat in a busy lane is noise."""
    assert residual_llr([1], [0.05], [0.0]) == pytest.approx(np.log(20) - 0.95)
    assert residual_llr([21], [20.0], [0.0]) < 0.05
    with pytest.raises(ValueError, match="expected none"):
        residual_llr([1], [0.0], [0.0])


def test_the_fast_excess_for_whole_counts_equals_the_exact_one():
    """#570: the redraws use a lookup table; it must give the same scores, zeros and impossible rows included."""
    rng = np.random.default_rng(0)
    want = np.r_[0.0, rng.gamma(0.5, 4.0, 200)][:, None]
    seen = rng.poisson(1.5 * want, (201, 300))
    np.testing.assert_allclose(_count_excess(seen, want), _excess(seen, want), atol=1e-9)
    assert not _count_excess(np.zeros((3, 2), int), np.ones((3, 1))).any()


def test_llr_grows_with_a_planted_burst_and_stays_small_without_one():
    """Known answer: over 20 null worlds 2 x llr averages 0.5 (half a chi-square with 1 degree of freedom)."""
    null, burst = [], []
    for seed in range(20):
        w = recurring_burst(seed, n_regions=20, n_days=365, extra=0.0, period_days=None)
        for r in w.truth["regions"].unique():
            _, y, mu = _region(w, r)
            null.append(residual_llr(y, mu, np.zeros(len(mu))))
        w = recurring_burst(seed, n_regions=20, n_days=365, extra=40.0, period_days=29.53)
        _, y, mu = _region(w, w.truth["region"])
        burst.append(residual_llr(y, mu, np.zeros(len(mu))))
    assert 2 * np.mean(null) == pytest.approx(0.5, abs=0.15)
    assert np.median(burst) > np.quantile(null, 0.95)


def _region(w, r):
    lk = w.looks.assign(region=w.looks["cell_id"].map(w.truth["regions"]))
    lk = lk[lk["region"] == r]
    days = (lk["date"] - lk["date"].min()).map(lambda d: d.days).to_numpy(float)
    return days, lk["y"].to_numpy(float), w.truth["mu"][lk.index].to_numpy(float)


def test_null_threshold_holds_its_false_alarm_rate():
    """On null worlds, regions above their own 5% threshold: 2-9% (200 regions)."""
    rng = np.random.default_rng(0)
    over = []
    for seed in range(10):
        w = recurring_burst(seed, n_regions=20, n_days=365, extra=0.0, period_days=None)
        for r in w.truth["regions"].unique():
            d, y, mu = _region(w, r)
            thr = null_threshold(d, y, mu, PERIODS, WINDOWS, 0.05, 199, rng)
            over.append(fold(d, y, mu, PERIODS, WINDOWS).llr > thr)
    assert 0.02 <= np.mean(over) <= 0.09


def test_a_tie_with_the_threshold_is_not_a_flag():
    """Boats are whole, so a region often holds exactly as many as its threshold allows, and is then no more unusual than
    chance. Rounding used to flag many of those ties (#595)."""
    rng, ties = np.random.default_rng(0), 0
    for known, sea in rng.uniform(0.5, 30, (300, 2)):
        bar = excess_threshold(known + sea, 0.05)
        scores = np.array([residual_llr([y], [known], [sea]) for y in range(150)])
        tied = np.isclose(scores, bar, rtol=1e-6, atol=0)
        ties += tied.sum()
        assert not (scores[tied] > bar).any()
    assert ties > 200


def test_strong_recurring_burst_is_found_blind():
    """Toy 2: +10x normal for 2-5 days per cycle, period unknown, found in at least 70% of 20 worlds at 5%."""
    rng = np.random.default_rng(1)
    found = 0
    for seed in range(20):
        w = recurring_burst(seed, n_regions=20, n_days=365, extra=20.0, period_days=29.53)
        d, y, mu = _region(w, w.truth["region"])
        found += fold(d, y, mu, PERIODS, WINDOWS).llr > null_threshold(
            d, y, mu, PERIODS, WINDOWS, 0.05, 199, rng
        )
    assert found >= 14


def test_fold_finds_the_planted_window_and_uses_the_looks_not_the_days():
    """Daily looks, 5 extra boats on days 3-5 of every 10: the fold returns that window; no looks fails loudly."""
    days = np.arange(100.0)
    y = np.where((days - 3) % 10 < 3, 5.0, 0.0)
    f = fold(days, y, np.full(100, 0.5), [7.0, 10.0, 13.0], WINDOWS)
    assert (f.period_days, f.phase_days, f.window_days) == (10.0, 3.0, 3.0)
    assert f.llr == pytest.approx(135 * np.log(97 / 27))  # without its best cycle: 135 on 27 of 97
    with pytest.raises(ValueError, match="no looks"):
        fold([], [], [], [7.0], WINDOWS)


def _one_burst(seed, length, extra=20.0):
    """A quiet year with one stretch of `length` days of extra activity: days, y, mu, its first day."""
    w = recurring_burst(seed, n_regions=20, n_days=365, extra=0.0, period_days=None)
    rng = np.random.default_rng(seed)
    d, y, mu = _region(w, w.truth["regions"].iloc[0])
    first = float(rng.choice(d[d < 300]))
    on = (d >= first) & (d < first + length)
    return d, y + rng.poisson(extra * on), mu, first


def test_one_busy_day_is_a_burst_and_not_a_rhythm():
    """#601: the Fastnet and Round Ireland races were flagged as yearly rhythms. 30 worlds, both tests at 5%."""
    rng = np.random.default_rng(2)
    rhythm, found = 0, 0
    for seed in range(30):
        d, y, mu, first = _one_burst(seed, 1)
        a = (PERIODS, WINDOWS, 0.05, 199, rng)
        rhythm += fold(d, y, mu, PERIODS, WINDOWS).llr > null_threshold(d, y, mu, *a)
        b = burst(d, y, mu)
        hit = b.start_day <= first < b.start_day + b.length_days
        found += hit and b.length_days <= 8 and b.llr > burst_threshold(d, y, mu, 0.05, 199, rng)
    assert rhythm <= 5 and found >= 24


def test_a_real_rhythm_survives_without_its_best_cycle():
    rng = np.random.default_rng(3)
    found = 0
    for seed in range(20):
        w = recurring_burst(seed, n_regions=20, n_days=365, extra=20.0, period_days=29.53)
        d, y, mu = _region(w, w.truth["region"])
        f = fold(d, y, mu, PERIODS, WINDOWS)
        thr = null_threshold(d, y, mu, PERIODS, WINDOWS, 0.05, 199, rng)
        found += f.llr > thr and f.cycles >= 3
    assert found >= 14


def test_a_weekly_rhythm_of_single_boats_is_found():
    """#568: 1 boat a week on the same weekday over two years, 20 of them seen, on top of 20 scattered ones. Judged
    against a normal that holds the rhythm itself, such weeks were missed almost every time."""
    rng, found = np.random.default_rng(7), 0
    d, mu = np.arange(0.0, 700.0, 2), np.full(350, 20 / 350)
    for _ in range(20):
        on = d % 7 == rng.integers(7)
        y = np.bincount(
            np.r_[rng.integers(350, size=20), rng.choice(np.flatnonzero(on), 20)], minlength=350
        )
        f = fold(d, y, mu, PERIODS, WINDOWS)
        found += f.llr > null_threshold(d, y, mu, PERIODS, WINDOWS, 0.05, 199, rng)
    assert found >= 14


def test_dropping_the_best_cycle_has_a_known_answer():
    """5 extra boats on days 3-5 of every 10, ten cycles: nine are left. One cycle alone scores nothing."""
    days = np.arange(100.0)
    y = np.where((days - 3) % 10 < 3, 5.0, 0.0)
    f = fold(days, y, np.full(100, 0.5), [10.0], [3.0])
    assert f.llr == pytest.approx(135 * np.log(97 / 27)) and f.cycles == 10  # on 27 of 97 days
    y = np.where(days == 50, 9.0, 0.0)
    assert fold(days, y, np.full(100, 0.5), [10.0], [3.0]).llr == 0


def test_bursts_of_any_length_are_found_and_dated():
    """A long, weak stretch and a short, strong one, 20 worlds each at 5%."""
    rng = np.random.default_rng(4)
    for length, extra in ((2, 20.0), (40, 4.0)):
        found = 0
        for seed in range(20):
            d, y, mu, first = _one_burst(seed, length, extra)
            b = burst(d, y, mu)
            overlap = min(b.start_day + b.length_days, first + length) - max(b.start_day, first)
            found += overlap > 0 and b.llr > burst_threshold(d, y, mu, 0.05, 199, rng)
        assert found >= 14, (length, found)


def test_a_burst_window_covers_exactly_its_length():
    """5 boats a day on days 10 to 13: the window of 4 days holds all 20, where a 25th of them belong, and nothing more.
    Only the shape of mu counts (#568): a burst that doubles its region's normal scores the same."""
    days = np.arange(100.0)
    b = burst(days, np.where((days >= 10) & (days < 14), 5.0, 0.0), np.full(100, 0.5))
    assert (b.start_day, b.length_days) == (10.0, 4.0)
    assert b.llr == pytest.approx(20 * np.log(25))
    assert burst(days, np.where((days >= 10) & (days < 14), 5.0, 0.0), np.ones(100)) == b


def test_burst_score_against_the_rest_of_the_region():
    """12 of 20 boats in 4 of 100 even days, where 0.8 belong, and 8 in the others, where 19.2 do."""
    days = np.arange(100.0)
    y = np.zeros(100)
    y[[20, 21, 22, 23]] = 3
    y[[50, 60, 70, 80, 90, 95, 97, 99]] = 1
    b = burst(days, y, np.ones(100))
    assert (b.start_day, b.length_days) == (20.0, 4.0)
    assert b.llr == pytest.approx(12 * np.log(12 / 0.8) + 8 * np.log(8 / 19.2))
    assert burst(days, np.zeros(100), np.ones(100)).llr == 0
    assert (
        burst_threshold(days, np.zeros(100), np.ones(100), 0.05, 99, np.random.default_rng(0)) == 0
    )


def test_boats_counted_in_fractions_score_and_never_get_a_free_flag():
    """Our own scenes weigh each detection by p_boat, so sums do not come out even: a window with every boat of the
    region in it left a hair below 0 outside, and no score. A region with half a boat in all had a bar of 0."""
    rng = np.random.default_rng(10)
    days, even = np.arange(140.0), np.ones(140)
    for _ in range(50):
        y = np.where(days % 7 == 3, rng.uniform(0.05, 0.9, 140), 0.0)
        f = fold(days, y, even, [7.0], WINDOWS)
        assert np.isfinite(f.llr) and f.llr > 0
        y = np.where((days >= 30) & (days < 62), rng.uniform(0.05, 0.9, 140), 0.0)
        assert np.isfinite(burst(days, y, even).llr)
    y = np.where(days == 50, 0.4, 0.0)
    assert 0 < burst(days, y, even).llr < burst_threshold(days, y, even, 0.05, 199, rng)
    bar = null_threshold(days, y, even, [7.0], WINDOWS, 0.05, 199, rng)
    assert not fold(days, y, even, [7.0], WINDOWS).llr > bar


def test_burst_threshold_holds_its_false_alarm_rate():
    """On null worlds, regions above their own 5% threshold: 2-9% (200 regions)."""
    rng = np.random.default_rng(5)
    over = []
    for seed in range(10):
        w = recurring_burst(seed, n_regions=20, n_days=365, extra=0.0, period_days=None)
        for r in w.truth["regions"].unique():
            d, y, mu = _region(w, r)
            over.append(burst(d, y, mu).llr > burst_threshold(d, y, mu, 0.05, 199, rng))
    assert 0.02 <= np.mean(over) <= 0.09


def test_planted_clumpiness_comes_back():
    """Counts that scatter (1 + c) times as much as Poisson, 5,000 days with 0.05 to 2 boats expected."""
    rng = np.random.default_rng(8)
    mu = rng.uniform(0.05, 2, 5000)
    assert clumpiness(rng.poisson(mu), mu) < 0.05
    for c in (0.15, 1.0):
        assert clumpiness(rng.poisson(rng.gamma(mu / c, c)), mu) == pytest.approx(c, rel=0.25)


def test_clumpy_traffic_does_not_raise_false_bursts():
    """#559: normal traffic with clumpiness 1, 200 null regions at 5%. A Poisson threshold flags far too many."""
    rng = np.random.default_rng(9)
    plain, clumpy = [], []
    for seed in range(10):
        w = recurring_burst(seed, n_regions=20, n_days=365, extra=0.0, period_days=None)
        regions = [_region(w, r) for r in w.truth["regions"].unique()]
        regions = [(d, rng.poisson(rng.gamma(mu, 1.0)), mu) for d, _, mu in regions]
        c = clumpiness(*(np.concatenate(z) for z in list(zip(*regions, strict=True))[1:]))
        for d, y, mu in regions:
            llr = burst(d, y, mu).llr
            plain.append(llr > burst_threshold(d, y, mu, 0.05, 199, rng))
            clumpy.append(llr > burst_threshold(d, y, mu, 0.05, 199, rng, c))
    assert np.mean(plain) > 0.2 and 0.02 <= np.mean(clumpy) <= 0.09


def test_the_rhythm_threshold_without_the_best_cycle_holds_its_false_alarm_rate():
    rng = np.random.default_rng(6)
    over = []
    for seed in range(5):
        w = recurring_burst(seed, n_regions=20, n_days=365, extra=0.0, period_days=None)
        for r in w.truth["regions"].unique():
            d, y, mu = _region(w, r)
            a = (PERIODS[::3], WINDOWS, 0.05, 199, rng)
            thr = null_threshold(d, y, mu, *a)
            over.append(fold(d, y, mu, PERIODS[::3], WINDOWS).llr > thr)
    assert np.mean(over) <= 0.11  # 100 regions: 5% expected, 11% is the top of its 99% range


def _cells(seed, extra):
    """x, y, detections, expectation and cell_id per cell of one 100-cell region."""
    w = small_hotspot(seed, side=10, n_days=365, normal=0.1, extra=extra)
    g = w.looks.assign(mu=w.truth["mu"]).groupby("cell_id")[["y", "mu"]].sum()
    g = g.reindex(w.cells["cell_id"])
    return w, w.cells["x_m"], w.cells["y_m"], g["y"].to_numpy(), g["mu"].to_numpy()


@pytest.mark.parametrize("clump", [0.0, 0.5])
@pytest.mark.parametrize("mu", [3.0, 30.0, 300.0])
def test_the_exact_excess_threshold_is_passed_as_often_as_asked(mu, clump):
    """#651: 400,000 drawn seas pass it at the asked rate or, as counts are whole, at the next one below."""
    rate, rng = 0.01, np.random.default_rng(4)
    drawn = rng.poisson(rng.gamma(mu / clump, clump, 400_000) if clump else mu, 400_000)
    bar = excess_threshold(mu, rate, clump)
    llr = _excess(drawn.astype(float), np.array(mu))
    at_bar = np.isclose(llr, bar) & (drawn > mu)
    assert (llr > bar).mean() <= rate * 1.1  # 1.1: three standard errors
    assert (
        (llr > bar) | at_bar
    ).mean() > rate * 0.9  # one boat lower would let through more than asked


def test_scan_finds_a_small_hotspot_the_whole_region_hides():
    """3 hot cells in 100 (#488), both tests at 5% false alarms: the scan finds at least 80% of 50, in the right
    place; judging the region as one finds far fewer."""
    rng = np.random.default_rng(0)
    found, whole = 0, 0
    for seed in range(50):
        w, x, y_m, y, mu = _cells(seed, extra=0.5)
        best = scan(x, y_m, y, mu)
        hit = best.llr > scan_threshold(x, y_m, mu, 0.05, 199, rng)
        found += hit and bool(set(w.cells["cell_id"].iloc[best.cells]) & w.truth["hot"])
        null = [residual_llr([n], [mu.sum()], [0.0]) for n in rng.poisson(mu.sum(), 199)]
        whole += residual_llr(y, mu, np.zeros(100)) > np.quantile(null, 0.95)
    assert found >= 40 and whole < 0.75 * found


def test_scan_threshold_holds_its_false_alarm_rate():
    """200 null regions at 5%: 2-9% exceed their threshold."""
    rng = np.random.default_rng(1)
    over = []
    for seed in range(200):
        _, x, y_m, y, mu = _cells(seed, extra=0.0)
        over.append(scan(x, y_m, y, mu).llr > scan_threshold(x, y_m, mu, 0.05, 199, rng))
    assert 0.02 <= np.mean(over) <= 0.09


def test_scan_known_answer_and_loud_failures():
    x, y_m = np.arange(5) * 2000.0, np.zeros(5)
    best = scan(x, y_m, [0, 0, 6, 4, 0], np.ones(5))
    assert set(best.cells) == {2, 3} and best.llr == pytest.approx(10 * np.log(5) - 8)
    with pytest.raises(ValueError, match="no cells"):
        scan([], [], [], [])
    with pytest.raises(ValueError, match="expected none"):
        scan([0.0], [0.0], [1], [0.0])


def test_the_chance_figure_is_right_and_the_bar_steadier_with_finer_redraws():
    """Scores drawn from an exponential, whose chance is known: exp(-score). Near the bar both come from the larger set;
    far below it the cheap one is enough."""
    rng = np.random.default_rng(0)
    calls = []

    def draws(n):
        calls.append(n)
        return rng.exponential(1.0, n)

    rate, near = 0.01, -np.log(0.01)
    coarse = [against_chance(near, draws, rate, 499, 1)[0] for _ in range(60)]
    fine, chance = np.array([against_chance(near, draws, rate, 499, 10) for _ in range(60)]).T
    assert np.std(fine) < 0.6 * np.std(coarse)
    assert abs(chance.mean() - 0.01) < 0.001
    calls.clear()
    assert abs(against_chance(1.0, draws, rate, 199, 10)[1] - np.exp(-1)) < 0.12
    assert calls == [199]


def test_hopeless_tests_stop_early_and_never_flag_and_close_ones_never_do():
    """Exponential scores, so the bar at 1 in 500 is log(500). A score chance reaches 1 time in 3 stops after the first
    redraws with a bar near the true one; a score at the bar stops early in none of 2,000 tries."""
    rng, sizes = np.random.default_rng(0), []

    def draws(n):
        sizes.append(n)
        return rng.exponential(1.0, n)

    bars = [against_chance(1.1, draws, 0.002, 999, 1)[0] for _ in range(300)]
    assert set(sizes) == {199} and min(bars) >= 1.1
    assert abs(np.mean(bars) - np.log(500)) < 0.3
    sizes.clear()
    for _ in range(2000):
        against_chance(np.log(500), draws, 0.002, 999, 1)
    assert sizes == [199, 800] * 2000


def test_a_regions_total_has_an_exact_chance():
    """The same distribution as the bar: a total just over it is rarer than the rate, one below is not."""
    for clump in (0.0, 0.5):
        bar = excess_threshold(12.0, 0.01, clump)
        totals = np.arange(12, 60)
        score = totals * np.log(totals / 12.0) - totals + 12.0
        chance = np.array([excess_chance(float(y), 12.0, clump) for y in totals])
        assert ((score > bar) == (chance <= 0.01)).all()


def test_a_score_far_over_the_bar_is_not_drawn_again_and_its_chance_has_the_right_size():
    """Exponential scores: 14 has a chance of 1 in 1.2 million, far beyond what 999 redraws can count."""
    rng, sizes = np.random.default_rng(0), []

    def draws(n):
        sizes.append(n)
        return rng.exponential(1.0, n)

    out = np.array([against_chance(14.0, draws, 0.002, 999, 10) for _ in range(100)])
    assert sizes == [199, 800] * 100 and (out[:, 0] < 14).all()
    assert abs(np.median(np.log(out[:, 1])) + 14) < 1

"""Days that run high or low over several regions at once (#673): learned from the neighbours, never from the region."""

import numpy as np

from engine.evidence import burst, burst_threshold, clumpiness, same_day

AT = np.array([(x * 15_000.0, y * 15_000.0) for x in range(5) for y in range(4)])


def _sea(seed: int, swing: float):
    """20 regions, 300 days, 0.4 boats a day; whole days are up or down by about `swing`."""
    rng = np.random.default_rng(seed)
    mu = np.full((300, 20), 0.4)
    day = rng.gamma(1 / swing**2, swing**2, (300, 1)) if swing else 1.0
    return rng.poisson(mu * day), mu, np.broadcast_to(day, mu.shape)


def test_shared_good_and_bad_days_are_recovered():
    y, mu, day = _sea(1, 0.8)
    f = same_day(y, mu, AT, 20)
    assert np.corrcoef(f.ravel(), day.ravel())[0, 1] > 0.8
    assert np.abs(f - day).mean() < 0.6 * np.abs(1 - day).mean()
    assert np.allclose((f * mu).sum(axis=0), mu.sum(axis=0))  # no region gains or loses boats


def test_without_shared_days_it_changes_almost_nothing():
    spread = [np.std(same_day(*_sea(s, 0)[:2], AT, 20)) for s in range(10)]
    assert np.mean(spread) < 0.06


def test_a_regions_own_burst_never_enters_its_own_factor():
    y, mu, _ = _sea(2, 0.8)
    busy = y.copy()
    busy[100, 7] += 40
    before, after = same_day(y, mu, AT, 20), same_day(busy, mu, AT, 20)
    assert after[100, 7] < before[100, 7] * 1.15  # only through the learned pull
    assert after[100, 6] > before[100, 6]  # its neighbour does see it


def test_a_busy_day_everywhere_is_no_regions_burst_and_a_local_one_still_is():
    """Seas with shared good days, 5% allowed. Judged against flat days the burst test fires far too often."""
    rng = np.random.default_rng(3)
    days, flat, fair, found = np.arange(300), 0, 0, 0

    def hit(y, mu, r, clump):
        return burst(days, y[:, r], mu[:, r]).llr > burst_threshold(
            days, y[:, r], mu[:, r], 0.05, 199, rng, clump
        )

    for seed in range(12):
        y, mu, _ = _sea(seed, 1.0)
        want = mu * same_day(y, mu, AT, 20)
        for r in range(0, 20, 2):
            flat += hit(y, mu, r, 0.0)
            fair += hit(y, want, r, clumpiness(y, want))
        y[150:152, 5] += 6
        want = mu * same_day(y, mu, AT, 20)
        found += hit(y, want, 5, clumpiness(y, want))
    print(flat, fair, found)
    assert flat > 30 and fair <= 12 and found >= 9

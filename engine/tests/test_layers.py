"""Layer 4 (static) known-answer tests: the known layer is recovered and does not absorb the residual beside it."""

from datetime import date, timedelta

import pytest

from core.split import Split
from engine.layers import expected, fit
from sim.worlds import known_plus_residual

START = date(2025, 1, 1)
PRIOR = 0.5  # the size of a hotspot: a far lower prior acts like many empty looks and shrinks real hotspots (#492)


def _world(seed):
    w = known_plus_residual(seed, n_days=730, beta=0.05, hotspot_rate=0.5)
    return w, Split(cutoff=START + timedelta(days=700))


def test_beta_and_residual_are_recovered():
    w, split = _world(0)
    m = fit(split.train(w.looks), w.truth["regions"], split, 0.9, prior_rate=PRIOR)
    assert m.beta["ais_hours"] == pytest.approx(w.truth["beta"], rel=0.2)
    r = m.residual.set_index("region_id")
    hot = w.truth["residual"].idxmax()
    assert r.loc[hot, "lo"] <= w.truth["residual"][hot] <= r.loc[hot, "hi"]


def test_hotspot_beside_the_known_ground_is_not_absorbed():
    """In 20 worlds the hotspot region has the largest residual at least 18 times."""
    wins = 0
    for seed in range(20):
        w, split = _world(seed)
        r = fit(
            split.train(w.looks), w.truth["regions"], split, 0.9, prior_rate=0.05
        ).residual.set_index("region_id")["rate"]
        wins += r.idxmax() == w.truth["residual"].idxmax()
    assert wins >= 18


def test_fit_refuses_looks_after_the_cutoff():
    w, _ = _world(0)
    with pytest.raises(ValueError, match="look-ahead"):
        fit(w.looks, w.truth["regions"], Split(cutoff=START), 0.9, prior_rate=PRIOR)


def test_expected_splits_each_look_into_known_and_residual():
    w, split = _world(0)
    m = fit(split.train(w.looks), w.truth["regions"], split, 0.9, prior_rate=PRIOR)
    e = expected(m, w.looks, w.truth["regions"])
    assert list(e.columns) == ["mu_known", "mu_residual"]
    assert (e >= 0).all().all() and e.index.equals(w.looks.index)


def test_residual_interval_covers_the_planted_hotspot():
    """100 worlds: the 90% interval holds the planted residual in 81-99% of them (90% +- 3 sigma)."""
    hits = []
    for seed in range(100):
        w = known_plus_residual(seed, n_days=365, beta=0.05, hotspot_rate=0.5)
        m = fit(w.looks, w.truth["regions"], Split(cutoff=date(2026, 6, 1)), 0.9, prior_rate=PRIOR)
        r = m.residual.set_index("region_id").loc["hotspot"]
        hits.append(r["lo"] <= 0.5 <= r["hi"])
    assert 0.81 <= sum(hits) / 100 <= 0.99


def test_unlooked_region_keeps_the_prior_and_unmapped_cells_fail():
    w, split = _world(0)
    train, regions = split.train(w.looks), w.truth["regions"]
    unseen = train[train["cell_id"].map(regions) != "quiet_a"]
    r = fit(unseen, regions, split, 0.9, prior_rate=PRIOR).residual.set_index("region_id")
    assert r.loc["quiet_a", "looks"] == 0
    assert r.loc["quiet_a", "rate"] == pytest.approx(PRIOR, rel=0.02)  # ignorance, never zero
    with pytest.raises(ValueError, match="have no region"):
        fit(train, regions.iloc[1:], split, 0.9, prior_rate=PRIOR)

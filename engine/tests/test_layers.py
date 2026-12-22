"""Layer 4 (static) known-answer tests: the known layer is recovered and does not absorb the residual beside it."""

from datetime import date, timedelta

import pytest

from core.split import Split
from engine.layers import expected, fit
from sim.worlds import known_plus_residual

stub = pytest.mark.xfail(
    raises=NotImplementedError, strict=True, reason="stub until its #481 fill issue lands"
)
START = date(2025, 1, 1)


def _world(seed):
    w = known_plus_residual(seed, n_days=730, beta=0.05, hotspot_rate=0.5)
    return w, Split(cutoff=START + timedelta(days=700))


@stub
def test_beta_and_residual_are_recovered():
    w, split = _world(0)
    m = fit(split.train(w.looks), w.truth["regions"], split, 0.9, prior_rate=0.05)
    assert m.beta["ais_hours"] == pytest.approx(w.truth["beta"], rel=0.2)
    r = m.residual.set_index("region_id")
    hot = w.truth["residual"].idxmax()
    assert r.loc[hot, "lo"] <= w.truth["residual"][hot] <= r.loc[hot, "hi"]


@stub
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


@stub
def test_fit_refuses_looks_after_the_cutoff():
    w, _ = _world(0)
    with pytest.raises(ValueError, match="look-ahead"):
        fit(w.looks, w.truth["regions"], Split(cutoff=START), 0.9, prior_rate=0.05)


@stub
def test_expected_splits_each_look_into_known_and_residual():
    w, split = _world(0)
    m = fit(split.train(w.looks), w.truth["regions"], split, 0.9, prior_rate=0.05)
    e = expected(m, w.looks, w.truth["regions"])
    assert list(e.columns) == ["mu_known", "mu_residual"]
    assert (e >= 0).all().all() and e.index.equals(w.looks.index)

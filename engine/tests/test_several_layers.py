"""Several known layers fitted at once (#584): each is recovered, neither absorbs a hotspot, copies are reported."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from core.split import Split
from engine.layers import expected, fit
from sim.worlds import known_plus_residual, two_known_layers

SPLIT = Split(cutoff=date(2027, 6, 1))
KNOWN = ["ais_hours", "fishing_hours"]
BETAS = {"ais_hours": 0.05, "fishing_hours": 0.12}


def _fit(w, looks=None, known=KNOWN):
    looks = w.looks if looks is None else looks
    return fit(looks, w.truth["regions"], SPLIT, 0.9, prior_rate=0.5, known=known)


def test_both_layers_are_recovered_and_the_hotspot_is_not_absorbed():
    """20 worlds: each beta within 25%, and within 10% on average (betas run a few percent low, as with one layer: the
    residual's prior is never exactly 0, so it takes a little of what a layer explains). The hotspot is the largest
    residual in at least 18, its 90% interval right in at least 14 (90% - 3 sigma), and different layers are not tied."""
    fits = [_fit(two_known_layers(s, n_days=730, betas=BETAS, hotspot=0.5)) for s in range(20)]
    for name, truth in BETAS.items():
        got = np.array([m.beta[name] for m in fits])
        assert got == pytest.approx(truth, rel=0.25)
        assert got.mean() == pytest.approx(truth, rel=0.10)
    rates = [m.residual.set_index("region_id") for m in fits]
    assert sum(r["rate"].idxmax() == "hotspot" for r in rates) >= 18
    hot = pd.DataFrame([r.loc["hotspot"] for r in rates])
    assert ((hot["lo"] <= 0.5) & (hot["hi"] >= 0.5)).sum() >= 14
    assert not any(m.tied for m in fits)


def test_the_order_of_the_layers_does_not_matter():
    w = two_known_layers(0, n_days=730, betas=BETAS, hotspot=0.5)
    a, b = _fit(w), _fit(w, known=KNOWN[::-1])
    assert a.beta == pytest.approx(b.beta, rel=0.005)
    assert a.residual["rate"].to_numpy() == pytest.approx(b.residual["rate"].to_numpy(), rel=0.02)


def test_a_layer_that_explains_nothing_changes_nothing_else():
    w = two_known_layers(0, n_days=730, betas=BETAS | {"fishing_hours": 0.0}, hotspot=0.5)
    both, one = _fit(w), _fit(w, known=["ais_hours"])
    assert both.beta["fishing_hours"] < 0.02 and not both.tied
    assert both.beta["ais_hours"] == pytest.approx(one.beta["ais_hours"], rel=0.05)


@pytest.mark.parametrize("copies", [1, 2])
def test_copies_of_a_layer_are_reported_and_only_their_sum_is_kept(copies):
    w = known_plus_residual(0, n_days=730, beta=0.05, hotspot_rate=0.5)
    rng = np.random.default_rng(0)
    names = ["ais_hours", *(f"copy{i}_hours" for i in range(copies))]
    looks = w.looks.assign(
        **{c: w.looks["ais_hours"] * rng.normal(1, 0.01, len(w.looks)) for c in names[1:]}
    )
    one, m = _fit(w, known=["ais_hours"]), _fit(w, looks, names)
    assert m.tied == (tuple(names),)
    assert sum(m.beta.values()) == pytest.approx(one.beta["ais_hours"], rel=0.02)
    a, b = (expected(f, looks, w.truth["regions"]) for f in (one, m))
    assert b["mu_known"].to_numpy() == pytest.approx(a["mu_known"].to_numpy(), rel=0.05)


def test_a_layer_with_no_data_fails_loudly():
    w = known_plus_residual(0, n_days=365, beta=0.05, hotspot_rate=0.5)
    with pytest.raises(ValueError, match="fishing_hours"):
        _fit(w)
    with pytest.raises(ValueError, match="fishing_hours"):
        _fit(w, w.looks.assign(fishing_hours=0.0))
    with pytest.raises(ValueError, match="one or more"):
        _fit(w, known=[])


def test_one_layer_gives_the_answer_of_the_exact_grid_it_replaced():
    """Numbers from the one-beta grid used before #584. Sampling the beta moves them by well under 1% of an interval."""
    w = known_plus_residual(0, n_days=730, beta=0.05, hotspot_rate=0.5)
    m = fit(
        w.looks, w.truth["regions"], SPLIT, 0.9, prior_rate=0.5, yearly=False
    )  # as that grid was
    assert m.beta["ais_hours"] == pytest.approx(0.049523, rel=0.001)
    r = m.residual.set_index("region_id")
    for name, old in {
        "ground": (0.059557, 0.007610, 0.156424),
        "hotspot": (0.409546, 0.329881, 0.493964),
        "quiet_a": (0.006504, 0.000658, 0.018670),
    }.items():
        got = r.loc[name, ["rate", "lo", "hi"]].to_numpy(float)
        assert got == pytest.approx(old, abs=0.01 * (old[2] - old[1]))

"""Layer 2 known-answer tests (spec "Testing discipline")."""

import numpy as np
import pytest

from engine.observation import expected, fit_rate, loglik
from sim.worlds import constant_rate


def test_expected_is_activity_times_exposure_times_p_detect():
    assert expected(2.0, [0.5, 1.0], [0.1, 0.9]).tolist() == pytest.approx([0.1, 1.8])


def test_a_clean_look_with_high_p_detect_says_more_than_one_with_low():
    """Seeing nothing is evidence of nothing only in proportion to how likely we were to see it."""
    drop_high = loglik(0, expected(0.0, 1.0, 0.9) + 1e-12) - loglik(0, expected(2.0, 1.0, 0.9))
    drop_low = loglik(0, expected(0.0, 1.0, 0.04) + 1e-12) - loglik(0, expected(2.0, 1.0, 0.04))
    assert drop_high > 10 * drop_low


def test_fit_rate_interval_covers_the_planted_rate_90_percent_of_the_time():
    """200 worlds; the 90% interval must cover the true rate in 85-95% of them (design: 90% coverage)."""
    hits = []
    for seed in range(200):
        w = constant_rate(seed, n_cells=1, n_days=365, rate=0.3)
        lk = w.looks
        _, lo, hi = fit_rate(lk["y"], lk["exposure"], lk["p_detect"], 0.9, prior_rate=1.0)
        hits.append(lo <= w.truth["rate"] <= hi)
    assert 0.85 <= np.mean(hits) <= 0.95


def test_fit_rate_uses_empty_looks():
    """Dropping the empty looks (the old pipeline's mistake) must change the estimate upward."""
    w = constant_rate(1, n_cells=20, n_days=365, rate=0.3)
    lk = w.looks
    full, _, _ = fit_rate(lk["y"], lk["exposure"], lk["p_detect"], 0.9, prior_rate=1.0)
    seen = lk[lk["y"] > 0]
    biased, _, _ = fit_rate(seen["y"], seen["exposure"], seen["p_detect"], 0.9, prior_rate=1.0)
    assert biased > 2 * full
    assert full == pytest.approx(
        w.truth["rate"], rel=0.4
    )  # about 60 detections in 20 cells: 3 sigma


def test_fit_rate_without_any_look_is_the_prior():
    """No looks is ignorance, never a zero: the answer is the prior, with its full width."""
    rate, lo, hi = fit_rate([], [], [], 0.9, prior_rate=0.2)
    assert rate == pytest.approx(0.2) and lo == pytest.approx(0.0103, abs=1e-4) and hi > 0.5

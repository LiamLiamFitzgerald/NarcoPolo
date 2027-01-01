"""Layer 2, the observation model (spec "Layer by layer", 2): a look sees on average activity x exposure x p_detect.

This is what separates "not seen" from "not there": a clean look with p_detect 0.9 is strong evidence of nothing,
one with p_detect 0.04 is almost none. Days with no look have no row; they are never a zero.
"""

import numpy as np
from scipy.stats import gamma, poisson


def expected(activity, exposure, p_detect) -> np.ndarray:
    """Expected detections per look."""
    return np.asarray(activity) * np.asarray(exposure) * np.asarray(p_detect)


def loglik(y, mu) -> np.ndarray:
    """Poisson log-likelihood of each look's detection count y given its expected count mu."""
    return poisson.logpmf(np.asarray(y), np.asarray(mu))


def fit_rate(
    y, exposure, p_detect, interval: float, prior_rate: float
) -> tuple[float, float, float]:
    """Activity rate behind a set of looks, with its central `interval` credible bounds: (rate, lo, hi).

    Uses every look, empty ones included. Conjugate Gamma posterior on Poisson thinning. The prior is
    exponential with mean prior_rate, the least-assuming one when only a mean is known; callers read it from config
    engine.residual_prior_rate and raise if that is null. Known-answer test: test_observation.py.
    """
    if not prior_rate > 0:
        raise ValueError(f"prior_rate must be positive, got {prior_rate}")
    seen = expected(
        1.0, exposure, p_detect
    ).sum()  # looks' worth of certain, full-cover observation
    post = gamma(1 + np.asarray(y).sum(), scale=1 / (1 / prior_rate + seen))
    lo, hi = post.interval(interval)
    return float(post.mean()), float(lo), float(hi)

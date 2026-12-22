"""Layer 2, the observation model (spec "Layer by layer", 2): a look sees on average activity x exposure x p_detect.

This is what separates "not seen" from "not there": a clean look with p_detect 0.9 is strong evidence of nothing,
one with p_detect 0.04 is almost none. Days with no look have no row; they are never a zero.
"""

import numpy as np
from scipy.stats import poisson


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
    raise NotImplementedError("observation.fit_rate (#481 fill issue: observation model)")

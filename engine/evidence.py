"""Layer 5 on the residual (engine/evidence): unexplained excess and recurrence, with per-region nulls.

Toy results (spec "Toy results"): old-style rank scoring never found a planted recurring burst; phase-folding the
residual did, at a threshold set on worlds with nothing planted.
"""

from dataclasses import dataclass

import numpy as np


def residual_llr(y, mu_known, mu_prior) -> float:
    """Log-likelihood ratio of a region's looks under 'residual above prior' vs 'prior residual'.

    With M = sum(mu_known + mu_prior) and Y = sum(y): Y log(Y/M) - (Y - M) if Y > M, else 0 (the profiled
    Poisson excess). Ratios add over looks; a clean look lowers it. Known-answer test: test_evidence.py.
    """
    seen, want = float(np.sum(y)), float(np.sum(mu_known) + np.sum(mu_prior))
    if seen <= want:
        return 0.0
    if want == 0:
        raise ValueError(
            f"{seen:g} detections in looks that expected none: check mu_known and mu_prior"
        )
    return seen * float(np.log(seen / want)) - (seen - want)


@dataclass(frozen=True)
class Fold:
    llr: float
    period_days: float
    phase_days: float
    window_days: float


def fold(days, y, mu, periods, windows) -> Fold:
    """Best phase-folded excess: for each period, phase (1-day steps) and window, the residual_llr of the looks
    that fall inside the window. days: day number of each look; mu: expected detections without the burst."""
    raise NotImplementedError("evidence.fold (#481 fill issue: recurrence)")


def null_threshold(
    days, y, mu, periods, windows, rate: float, n_shuffles: int, rng: np.random.Generator
) -> float:
    """The fold llr this region exceeds by chance at `rate`: the (1 - rate) quantile of fold().llr over
    n_shuffles circular shifts of (y, mu) against days. Keeps the region's own autocorrelation and look schedule."""
    raise NotImplementedError("evidence.null_threshold (#481 fill issue: recurrence)")

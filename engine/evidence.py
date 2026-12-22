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
    return float(_excess(np.array(seen), np.array(want)))


def _excess(seen: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Elementwise Y log(Y/M) - (Y - M) where Y > M > 0, else 0."""
    out = np.zeros(np.shape(seen))
    up = (seen > want) & (want > 0)
    np.log(seen, out=out, where=up)
    return np.where(up, seen * (out - np.log(np.where(up, want, 1))) - (seen - want), 0.0)


@dataclass(frozen=True)
class Fold:
    llr: float
    period_days: float
    phase_days: float
    window_days: float


def fold(days, y, mu, periods, windows) -> Fold:
    """Best phase-folded excess: for each period, phase (1-day steps) and window, the residual_llr of the looks
    that fall inside the window. days: day number of each look; mu: expected detections without the burst."""
    d, seen, want = _daily(days, y, mu)
    grid, inside = _windows(d, periods, windows)
    llr = _excess(inside @ seen, inside @ want)
    best = int(llr.argmax())
    period, phase, window = grid[best]
    return Fold(float(llr[best]), float(period), float(phase), float(window))


def _daily(days, y, mu) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Look days in order, with that day's total detections and expectation."""
    d, at = np.unique(np.asarray(days, float), return_inverse=True)
    if not len(d):
        raise ValueError("no looks to fold")
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    if (bad := (y > 0) & (mu <= 0)).any():
        raise ValueError(f"{int(bad.sum())} looks have detections but expected none: check mu")
    return d, np.bincount(at, y), np.bincount(at, mu)


def _windows(d: np.ndarray, periods, windows) -> tuple[np.ndarray, np.ndarray]:
    """Every (period, phase, window) tried, and which look days fall inside each (one row per trial)."""
    grid = np.array([(p, f, w) for p in periods for f in np.arange(0, p, 1.0) for w in windows])
    period, phase, window = grid.T[:, :, None]
    return grid, ((d - phase) % period < window).astype(float)


def null_threshold(
    days, y, mu, periods, windows, rate: float, n_shuffles: int, rng: np.random.Generator
) -> float:
    """The fold llr this region exceeds by chance at `rate`: the (1 - rate) quantile of fold().llr over
    n_shuffles redraws of its detections from Poisson(mu), on its own look days.

    Not a circular shift of (y, mu): sliding a series in time keeps its rhythm, and fold searches every phase, so a
    real burst scores as high in its own null (#490). This null is only as good as mu: a normal set too low, or
    traffic clumpier than Poisson, raises false alarms.
    """
    d, _, want = _daily(days, y, mu)
    _, inside = _windows(d, periods, windows)
    drawn = rng.poisson(want[:, None], (len(d), n_shuffles))
    best = _excess(inside @ drawn, (inside @ want)[:, None]).max(axis=0)
    return float(np.quantile(best, 1 - rate))

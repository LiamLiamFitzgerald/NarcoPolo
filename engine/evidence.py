"""Layer 5 on the residual (engine/evidence): unexplained excess and recurrence, with per-region nulls.

Toy results (spec "Toy results"): old-style rank scoring never found a planted recurring burst; phase-folding the
residual did, at a threshold set on worlds with nothing planted.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.grid import centroid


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


@dataclass(frozen=True)
class Cluster:
    llr: float
    cells: np.ndarray  # positions in the arrays given to scan


def scan(x_m, y_m, y, mu) -> Cluster:
    """The group of neighbouring cells in one region with the strongest excess (Kulldorff's circular scan): each cell
    with its nearest neighbours, every size up to the whole region. y, mu: detections and expectation per cell."""
    order = _nearest(x_m, y_m)
    y, mu = _per_cell(y, mu)
    llr = _excess(y[order].cumsum(axis=1), mu[order].cumsum(axis=1))
    centre, size = np.unravel_index(llr.argmax(), llr.shape)
    return Cluster(float(llr[centre, size]), order[centre, : size + 1])


def scan_threshold(x_m, y_m, mu, rate: float, n_shuffles: int, rng: np.random.Generator) -> float:
    """The scan llr this region exceeds by chance at `rate`, from n_shuffles redraws of its detections from
    Poisson(mu). Only as good as mu, as null_threshold."""
    order = _nearest(x_m, y_m)
    _, mu = _per_cell(np.zeros(len(order)), mu)
    drawn = rng.poisson(mu[:, None], (len(mu), n_shuffles))
    best = np.zeros(n_shuffles)
    for near in order:  # one centre at a time keeps memory small in a large region
        got = _excess(drawn[near].cumsum(axis=0), mu[near].cumsum()[:, None])
        best = np.maximum(best, got.max(axis=0))
    return float(np.quantile(best, 1 - rate))


def _nearest(x_m, y_m) -> np.ndarray:
    """For each cell, every cell of the region from nearest to farthest, itself first."""
    x, y = np.asarray(x_m, float), np.asarray(y_m, float)
    if not len(x):
        raise ValueError("no cells to scan")
    return np.argsort(np.hypot(x[:, None] - x, y[:, None] - y), axis=1, kind="stable")


def _per_cell(y, mu) -> tuple[np.ndarray, np.ndarray]:
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    if (bad := (y > 0) & (mu <= 0)).any():
        raise ValueError(f"{int(bad.sum())} cells have detections but expected none: check mu")
    return y, mu


def excess_threshold(
    mu_total: float, rate: float, n_shuffles: int, rng: np.random.Generator
) -> float:
    """The residual_llr a region exceeds by chance at `rate`, from redraws of its total from Poisson(mu_total)."""
    drawn = rng.poisson(mu_total, n_shuffles).astype(float)
    return float(np.quantile(_excess(drawn, np.full(n_shuffles, mu_total)), 1 - rate))


KINDS = ("excess", "cluster", "recurrence")


def table(
    looks: pd.DataFrame,
    regions: pd.Series,
    expected: pd.DataFrame,
    periods,
    windows,
    per_region_year: float,
    n_shuffles: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """engine/evidence rows: three questions per region, each against its own redrawn null.

    excess: does the whole region hold more than the known layer plus the sea's average residual (one rate, the same
        everywhere)?
    cluster: does a group of its cells hold more than the region's own average?
    recurrence: does its activity come back at a regular phase, beyond its own average?

    per_region_year false alarms are shared equally by the three over the years the looks span.
    """
    days = pd.to_datetime(looks["date"])
    years = ((days.max() - days.min()).days + 1) / 365.25
    rate = per_region_year * years / len(KINDS)
    if rate * n_shuffles < 1:
        raise ValueError(f"{n_shuffles} redraws cannot resolve a false-alarm rate of {rate:.2g}")
    seen = looks["exposure"] * looks["p_detect"]
    everywhere = max(0.0, (looks["y"] - expected["mu_known"]).sum() / seen.sum())
    lk = looks.assign(
        region=looks["cell_id"].map(regions),
        day=(days - days.min()).dt.days,
        known=expected["mu_known"],
        sea=everywhere * seen,
        own=expected["mu_known"] + expected["mu_residual"],
    )
    rows = []
    for name, g in lk.groupby("region"):
        cell = g.groupby("cell_id")[["y", "own"]].sum()
        x, y_m = np.array([centroid(str(c)) for c in cell.index]).T
        best = scan(x, y_m, cell["y"], cell["own"])
        turn = fold(g["day"], g["y"], g["own"], periods, windows)
        total = float((g["known"] + g["sea"]).sum())
        rows += [
            (name, "excess", residual_llr(g["y"], g["known"], g["sea"]),
             excess_threshold(total, rate, n_shuffles, rng), None, None, None, None),
            (name, "cluster", best.llr, scan_threshold(x, y_m, cell["own"], rate, n_shuffles, rng),
             None, None, None, " ".join(cell.index[best.cells])),
            (name, "recurrence", turn.llr,
             null_threshold(g["day"], g["y"], g["own"], periods, windows, rate, n_shuffles, rng),
             turn.period_days, turn.phase_days, turn.window_days, None),
        ]  # fmt: skip
    out = pd.DataFrame(
        rows,
        columns=[
            "region_id",
            "kind",
            "llr",
            "threshold",
            "period_days",
            "phase_days",
            "window_days",
            "cells",
        ],
    )
    for c in ("period_days", "phase_days", "window_days"):
        out[c] = out[c].astype(float)
    return out.assign(flag=out["llr"] > out["threshold"])

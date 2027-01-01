"""Layer 4 (static, no movement): known layers + residual, fitted jointly (spec "Core idea").

    E[y] = (beta . known_covariates + residual[region] x season) x exposure x p_detect,   beta >= 0, residual >= 0

The residual has the same prior everywhere (config engine.residual_prior_rate). Fitting jointly means the result
does not depend on the order layers are removed; fitting the betas on labelled covariates keeps the known
layers from soaking up unexplained activity next to it. The season is one yearly wave shared by the whole sea (#591), so
no place can hide a busy month of its own in it.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln, logsumexp, xlogy
from scipy.stats import chi2, gamma, norm, qmc

from core.split import Split

# numerical integration, not model settings: grid points per residual, sample points for the betas (a power of 2),
# the fewest of them that may carry the answer, and the tail weight of the distribution they are drawn from
_GRID, _POINTS, _MIN_EFFECTIVE, _T_DF = 200, 512, 100, 5


@dataclass(frozen=True)
class Fit:
    beta: dict[str, float]  # detections per unit of each known covariate (e.g. per AIS vessel-hour)
    residual: (
        pd.DataFrame
    )  # region_id, rate, lo, hi, looks: residual activity per region with its interval
    # groups of layers the data cannot tell apart: only their summed contribution means anything, not each beta
    tied: tuple[tuple[str, ...], ...] = ()
    # detections per unit of exposure x p_detect at the listed fixed objects of each cell that has any (#581)
    fixed: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    # (level, sine, cosine) of the log of the yearly wave on every residual; its average over the looks is 1 (#591)
    season: tuple[float, float, float] = (0.0, 0.0, 0.0)


def fit(
    looks: pd.DataFrame,
    regions: pd.Series,
    split: Split,
    interval: float,
    prior_rate: float,
    known: Sequence[str] = ("ais_hours",),
    yearly: bool = True,
) -> Fit:
    """Joint non-negative Poisson fit. Raises on looks at or after split.cutoff (split.assert_train first): callers pass
    split.train(looks). Every residual has the same exponential prior with mean prior_rate (engine.residual_prior_rate).

    looks: engine/looks rows. regions: region_id per cell_id. known: the looks columns that are known layers (the keys
    of config engine.known_layers); a missing or all-zero one raises. yearly: learn the sea's season too, from looks that
    fall in all twelve months (test_season.py).
    Known-answer tests: test_layers.py (residual recovered and not absorbed by the known layers next to it) and
    test_several_layers.py (each of two layers recovered; two copies of one layer reported as tied).
    """
    split.assert_train(looks)
    if not prior_rate > 0:
        raise ValueError(f"prior_rate must be positive, got {prior_rate}")
    known = list(known)
    if not known or len(set(known)) < len(known):
        raise ValueError(f"known layers must be one or more different columns, got {known}")
    if missing := [k for k in known if k not in looks]:
        raise ValueError(f"looks have no column for known layers: {', '.join(missing)}")
    region = pd.Categorical(_region_of(looks, regions), categories=pd.unique(regions))
    seen = (looks["exposure"] * looks["p_detect"]).to_numpy(float)
    y, fixed = looks["y"].to_numpy(float), pd.Series(dtype=float)
    if "y_fixed" in looks:
        # An object's grid spot and the rest of its cell are separate counts, so the joint fit splits in two: the spot
        # gives each object its own rate, the rest gives the betas and residuals. The object cannot take up boats
        # elsewhere in its cell. shortcut: the residual's share of that one spot is ignored
        y = y - looks["y_fixed"].to_numpy(float)
        sums = pd.DataFrame({"y": looks["y_fixed"], "seen": seen}).groupby(looks["cell_id"]).sum()
        sums = sums[sums["y"] > 0]
        fixed = sums["y"] / sums["seen"]
    x = looks[known].to_numpy(float)
    total = seen @ x
    if (total == 0).any():
        empty = ", ".join(k for k, t in zip(known, total, strict=True) if t == 0)
        raise ValueError(f"no look has any activity in known layers: {empty}")
    # Work in shares: the detections a layer would explain, over all detections. Puts every beta on one scale.
    unit = max(y.sum(), 1) / total

    def given(wave: np.ndarray) -> tuple[list, _Marginal]:
        """The model once each look's season is known: it scales the residual, so divide it out of everything else."""
        # Given the betas the regions are independent, so each residual is integrated out exactly on its own grid.
        # Empty looks enter through `total` and `weight`; only looks with detections need the log term.
        weights = np.bincount(region.codes, seen * wave, len(region.categories)) + 1 / prior_rate
        parts = []
        for code, weight in enumerate(weights):
            hit = (region.codes == code) & (y > 0)
            rows, which = np.unique(x[hit] / wave[hit, None] * unit, axis=0, return_inverse=True)
            n = np.bincount(which.ravel(), y[hit], len(rows))
            parts.append((n, rows, weight, _rates(n.sum(), weight)))
        return parts, _Marginal(parts, unit * total)

    curve = (0.0, 0.0, 0.0)
    wave = np.ones(len(looks))
    days = pd.to_datetime(looks["date"])
    if yearly and days.dt.month.nunique() == 12:  # nobody can guess a season they have not seen
        for _ in range(20):
            b = given(wave)[1].peak()[0] * unit
            rate = residual_rates(
                region.codes,
                y,
                x @ b / wave,
                seen * wave,
                len(region.categories),
                interval,
                prior_rate,
            )[0]
            old, curve = curve, _wave(days, y, x @ b, rate[region.codes], seen)
            wave = _season(curve, days)
            if np.allclose(old, curve, atol=1e-3):
                break
        else:
            raise RuntimeError("the season did not settle")
    parts, model = given(wave)

    best, top = model.peak()
    points, w, logs = _sample(model, best)
    rows = []
    for i, (name, (*_, r)) in enumerate(zip(region.categories, parts, strict=True)):
        g = logs[:, i]  # one row per point: log density over this region's residual grid
        density = w @ np.exp(g - logsumexp(g, axis=1, keepdims=True))
        rows.append((name, *_summary(density, r, interval), int((region.codes == i).sum())))
    residual = pd.DataFrame(rows, columns=["region_id", "rate", "lo", "hi", "looks"])
    beta = dict(zip(known, (w @ points * unit).tolist(), strict=True))
    return Fit(beta, residual, _tied(model, top, known, interval), fixed, curve)


class _Marginal:
    """Log posterior of the betas with every region's residual integrated out. It is concave, so it has one peak."""

    def __init__(self, parts: list, cost: np.ndarray):
        self.parts, self.cost = parts, cost  # cost: expected detections per unit of each beta

    def regions(self, b: np.ndarray) -> np.ndarray:
        """One row per region, log density over its residual grid up to a constant, without the shared beta term."""
        return np.array(
            [n @ np.log((x @ b)[:, None] + r) - rate * r for n, x, rate, r in self.parts]
        )

    def slopes(self, b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """(log posterior, gradient, curvature = minus its second derivative) at b."""
        logs = self.regions(b)
        slope, curve = -self.cost.copy(), np.zeros((len(b), len(b)))
        for (n, x, _, r), g in zip(self.parts, logs, strict=True):
            p = np.exp(g - logsumexp(g))
            pull = 1 / ((x @ b)[:, None] + r)
            s = (n[:, None] * pull).T @ x  # per residual value, the slope in each beta
            mean = p @ s
            slope += mean
            curve += (x * (n * (pull**2 @ p))[:, None]).T @ x - (s - mean).T @ (s * p[:, None])
        return float(np.asarray(logsumexp(logs, axis=1)).sum() - self.cost @ b), slope, curve

    def peak(self, without: Sequence[int] = ()) -> tuple[np.ndarray, float]:
        """(betas, log posterior) at the highest point, with the layers in `without` held at 0."""
        k = len(self.cost)

        def down(b):
            value, slope, _ = self.slopes(b)
            return -value, -slope

        bounds = [(0, 0 if i in without else None) for i in range(k)]
        start = np.array([0.0 if i in without else 1 / (k + 1) for i in range(k)])
        found = minimize(down, start, jac=True, method="L-BFGS-B", bounds=bounds)
        if not np.isfinite(found.fun):
            raise RuntimeError(f"the known layers' fit did not converge: {found.message}")
        return found.x, -float(found.fun)


def _sample(model: _Marginal, centre: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points (one row of betas each), the weights that average over the betas' posterior, and model.regions at each
    point. Importance sampling from a Student t around the peak, re-centred on its own result until enough points
    count. Same points every run."""
    k = len(centre)
    u = qmc.Sobol(k + 1, rng=np.random.default_rng(0)).random(_POINTS)
    noise = norm.ppf(u[:, :k]) * np.sqrt(_T_DF / chi2.ppf(u[:, k:], _T_DF))
    log_q = -(_T_DF + k) / 2 * np.log1p((noise**2).sum(axis=1) / _T_DF)
    # adding 1 keeps identical layers finite: a share cannot be uncertain by more than about 1
    cov = np.linalg.inv(model.slopes(centre)[2] + np.eye(k))
    for _ in range(10):
        points = centre + noise @ np.linalg.cholesky(cov).T
        inside = (points >= 0).all(axis=1)
        points = points[inside]
        logs = np.array([model.regions(p) for p in points])
        w = np.asarray(logsumexp(logs, axis=2)).sum(axis=1) - points @ model.cost - log_q[inside]
        w = np.exp(w - logsumexp(w))
        if 1 / (w**2).sum() >= _MIN_EFFECTIVE:
            return points, w, logs
        centre = w @ points
        cov = (points - centre).T @ ((points - centre) * w[:, None])
    raise RuntimeError("the known layers' posterior could not be sampled: too few points count")


def _tied(
    model: _Marginal, top: float, known: list[str], interval: float
) -> tuple[tuple[str, ...], ...]:
    """Smallest groups of layers where any one can go without a noticeable loss, but not all of them together.
    Noticeable: a likelihood ratio past the `interval` point of its null. The loss beyond what the layers cost one by
    one is what counts, so two weak but different layers are not called tied."""
    noticeable = chi2.ppf(interval, 1) / 2
    if len(known) == 1:
        return ()
    alone = {i: top - model.peak([i])[1] for i in range(len(known))}
    spare = [i for i, loss in alone.items() if loss < noticeable]
    groups: list[tuple[int, ...]] = []
    for size in range(2, len(spare) + 1):
        for group in combinations(spare, size):
            if any(set(g) <= set(group) for g in groups):
                continue
            if top - model.peak(group)[1] - sum(alone[i] for i in group) > noticeable:
                groups.append(group)
    return tuple(tuple(known[i] for i in g) for g in groups)


def _season(curve: tuple[float, float, float], days: pd.Series) -> np.ndarray:
    level, sine, cosine = curve
    angle = 2 * np.pi * days.dt.day_of_year.to_numpy() / 365.25
    return np.exp(level + sine * np.sin(angle) + cosine * np.cos(angle))


def _wave(days, y, known, rate, seen) -> tuple[float, float, float]:
    """The yearly wave that best explains the looks, given what each expects from the known layers and its residual."""
    angle = 2 * np.pi * days.dt.day_of_year.to_numpy() / 365.25
    x = np.c_[np.sin(angle), np.cos(angle)]

    def down(b: np.ndarray) -> tuple[float, np.ndarray]:
        # a standard normal prior on both: a nudge towards no season where there is next to no data
        f = np.exp(x @ b)
        mu = (known + rate * f) * seen
        with np.errstate(divide="ignore", invalid="ignore"):
            loss = mu.sum() - xlogy(y, mu).sum() + (b**2).sum() / 2
            pull = np.where(y > 0, 1 - y / mu, 1) * rate * f * seen
        return float(loss), x.T @ pull + b

    b = minimize(down, np.zeros(2), jac=True, method="L-BFGS-B", bounds=[(-5, 5)] * 2).x
    f = np.exp(x @ b)
    return float(np.log(seen.sum() / (f @ seen))), float(b[0]), float(b[1])


def season(model: Fit, looks: pd.DataFrame) -> np.ndarray:
    """Per look: how many times its usual residual a place has at that time of year."""
    return _season(model.season, pd.to_datetime(looks["date"]))


def known_rate(model: Fit, looks: pd.DataFrame) -> pd.Series:
    """Per look: activity from all known layers and listed objects together, before exposure x p_detect."""
    objects = looks["cell_id"].map(model.fixed).fillna(0.0)  # no listed object seen in this cell
    return looks[list(model.beta)] @ pd.Series(model.beta) + objects


def _rates(detections, weight) -> np.ndarray:
    """Grid midpoints covering every residual rate these detections allow, whatever the known layers explain."""
    upper = gamma.ppf(1 - 1e-9, 1 + detections, scale=1 / weight)
    return (np.arange(_GRID) + 0.5) * upper / _GRID


def _summary(density: np.ndarray, r: np.ndarray, interval: float) -> tuple[float, float, float]:
    """(mean, lo, hi) of a density on grid midpoints r; its cdf is reached at each step's upper edge."""
    tails = [(1 - interval) / 2, (1 + interval) / 2]
    lo, hi = np.interp(tails, density.cumsum(), r + r[0])
    return float(density @ r), float(lo), float(hi)


def residual_rates(
    place, y, known_rate, seen, n_places: int, interval: float, prior_rate, prior_shape: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rate, lo, hi) of the residual at each place once the known layers are fitted. One entry per look: place is
    0 .. n_places - 1, known_rate the known layers' activity, seen is exposure x p_detect. The prior is a gamma with
    mean prior_rate (one, or one per place) and prior_shape; shape 1 is fit's exponential. No looks gives it back."""
    r, edge, log_density, _ = _posterior(
        place, y, known_rate, seen, n_places, prior_rate, prior_shape
    )
    density = np.exp(log_density - logsumexp(log_density, axis=1, keepdims=True))
    tails = [(1 - interval) / 2, (1 + interval) / 2]
    lo, hi = np.array(
        [np.interp(tails, d.cumsum(), e) for d, e in zip(density, edge, strict=True)]
    ).T
    return (density * r).sum(axis=1), lo, hi


def _posterior(place, y, known_rate, seen, n_places: int, mean, shape: float):
    """Per place, on _GRID steps: rates, their upper edges and log posterior mass; and each place's log likelihood.

    Steps are even in r ** min(shape, 1): a prior with shape below 1 piles up at 0 and is flat on that scale."""
    place, y, known_rate = np.asarray(place), np.asarray(y, float), np.asarray(known_rate, float)
    prior = np.broadcast_to(shape / np.asarray(mean, float), n_places)
    weight = (np.bincount(place, seen, n_places) + prior)[:, None]
    detections = np.bincount(place, y, n_places)[:, None]
    upper = gamma.ppf(1 - 1e-9, shape + detections, scale=1 / weight)
    power = min(shape, 1.0)
    r = upper * ((np.arange(_GRID) + 0.5) / _GRID) ** (1 / power)
    edge = upper * ((np.arange(_GRID) + 1) / _GRID) ** (1 / power)
    log_density = (shape - power) * np.log(r) - weight * r
    hit = y > 0
    np.add.at(log_density, place[hit], np.log(known_rate[hit, None] + r[place[hit]]) * y[hit, None])
    step = shape * np.log(prior) - gammaln(shape) - np.log(power * _GRID) + power * np.log(upper).T
    return r, edge, log_density, logsumexp(log_density, axis=1) + step[0]


def log_likelihood(place, y, known_rate, seen, n_places: int, mean, shape: float) -> float:
    """How well a gamma prior (its mean per place, one shape) explains every place's looks, up to a constant."""
    return float(_posterior(place, y, known_rate, seen, n_places, mean, shape)[3].sum())


def learn_prior(place, y, known_rate, seen, n_places: int, mean=None) -> tuple[float, float]:
    """(shape, mean) of the gamma that best explains every place's looks at once: how often a place is quiet and how
    far the busy ones stand out (#629). One prior for all of them, so no place gets a normal of its own to hide in.

    mean: a known mean per place instead; then the second number is 1 and only the shape is learned. A place without
    looks says nothing. Known-answer test: test_prior.py."""
    args = (np.asarray(place), y, known_rate, seen, n_places)
    lowest = 1 / float(np.sum(seen))  # one boat in all the looks: less cannot be told from none

    def loss(x: np.ndarray) -> float:
        m = np.exp(x[1]) if mean is None else mean
        return -float(_posterior(*args, m, float(np.exp(x[0])))[3].sum())

    shapes = (np.log(1e-2), np.log(1e2))  # from "a few places hold everything" to "all alike"
    if mean is not None:
        best = minimize_scalar(lambda k: loss(np.array([k])), bounds=shapes, method="bounded")
        return float(np.exp(best.x)), 1.0  # pyright: ignore[reportAttributeAccessIssue]
    start = np.log(max(lowest, float(np.sum(y)) / float(np.sum(seen))))
    box = [shapes, (np.log(lowest), max(start, np.log(lowest)) + np.log(10))]
    best = minimize(loss, [np.log(0.5), start], method="Nelder-Mead", bounds=box)
    return float(np.exp(best.x[0])), float(np.exp(best.x[1]))


def _region_of(looks: pd.DataFrame, regions: pd.Series) -> np.ndarray:
    region = looks["cell_id"].map(regions)
    if region.isna().any():
        raise ValueError(
            f"{looks.loc[region.isna(), 'cell_id'].nunique()} looked cells have no region"
        )
    return region.to_numpy()


def expected(model: Fit, looks: pd.DataFrame, regions: pd.Series) -> pd.DataFrame:
    """Per look: mu_known and mu_residual (expected detections from each part), same index as looks."""
    seen = looks["exposure"] * looks["p_detect"]
    rate = model.residual.set_index("region_id")["rate"]
    return pd.DataFrame(
        {
            "mu_known": known_rate(model, looks) * seen,
            "mu_residual": rate.reindex(_region_of(looks, regions)).to_numpy()
            * season(model, looks)
            * seen,
        },
        index=looks.index,
    )

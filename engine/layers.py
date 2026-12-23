"""Layer 4 (static, no movement): known layers + residual, fitted jointly (spec "Core idea").

    E[y] = (beta . known_covariates + residual[region]) x exposure x p_detect,   beta >= 0, residual >= 0

The residual has the same prior everywhere (config engine.residual_prior_rate). Fitting jointly means the result
does not depend on the order layers are removed; fitting beta on AIS-labelled covariates keeps the known layer
from soaking up unexplained activity next to it.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import gamma

from core.split import Split

_GRID = 200  # numerical integration points for beta and for each residual, not a model setting
_TINY = 1e-300  # keeps log(0) finite where beta and the residual are both 0
# shortcut: one known covariate (ais_hours); a second one (fishing, #476) needs EM or sampling instead of a beta grid


@dataclass(frozen=True)
class Fit:
    beta: dict[str, float]  # detections per unit of each known covariate (e.g. per AIS vessel-hour)
    residual: (
        pd.DataFrame
    )  # region_id, rate, lo, hi, looks: residual activity per region with its interval


def fit(
    looks: pd.DataFrame, regions: pd.Series, split: Split, interval: float, prior_rate: float
) -> Fit:
    """Joint non-negative Poisson fit. Raises on looks at or after split.cutoff (split.assert_train first): callers pass
    split.train(looks). Every residual has the same exponential prior with mean prior_rate (engine.residual_prior_rate).

    looks: engine/looks rows. regions: region_id per cell_id. Known covariates = config engine.known_layers.
    Known-answer test: test_layers.py (residual recovered and not absorbed by the known layer next to it).
    """
    split.assert_train(looks)
    if not prior_rate > 0:
        raise ValueError(f"prior_rate must be positive, got {prior_rate}")
    region = _region_of(looks, regions)
    y = looks["y"].to_numpy(float)
    seen = (looks["exposure"] * looks["p_detect"]).to_numpy(float)
    hours = looks["ais_hours"].to_numpy(float)
    known = float((hours * seen).sum())
    if known == 0:
        raise ValueError("no look has AIS hours: the known layer cannot be fitted")

    # Given beta the regions are independent, so the posterior is exact on a grid: weigh each beta by how well it
    # explains every region with that region's residual integrated out, then average the residuals over beta.
    # Empty looks enter through `seen` and `known`; only looks with detections need the log term.
    names = pd.unique(regions)
    parts = []
    for name in names:
        mine = region == name
        hit = mine & (y > 0)
        weight = seen[mine].sum() + 1 / prior_rate
        parts.append((y[hit], hours[hit], weight, _rates(y[hit].sum(), weight)))

    def log_post(betas: np.ndarray) -> list[np.ndarray]:
        """Per region, log density over (beta, r) up to a constant; the shared beta term is added below."""
        return [
            np.array([np.log(b * h[:, None] + r + _TINY).T @ n for b in betas]) - rate * r
            for n, h, rate, r in parts
        ]

    def beta_weight(betas: np.ndarray, logs: list[np.ndarray]) -> np.ndarray:
        w = -betas * known + np.sum([logsumexp(g, axis=1) for g in logs], axis=0)
        return np.exp(w - logsumexp(w))

    betas = np.linspace(0, float(gamma.ppf(1 - 1e-9, 1 + y.sum(), scale=1 / known)), _GRID)
    for _ in range(
        2
    ):  # zoom in: the first grid spans everything possible, beta's posterior is narrow
        likely = betas[beta_weight(betas, log_post(betas)) > 1e-9]
        step = betas[1] - betas[0]
        betas = np.linspace(max(0.0, likely[0] - step), likely[-1] + step, _GRID)
    logs = log_post(betas)
    weight = beta_weight(betas, logs)

    rows = []
    for name, (*_, r), g in zip(names, parts, logs, strict=True):
        density = weight @ np.exp(g - logsumexp(g, axis=1, keepdims=True))
        rows.append((name, *_summary(density, r, interval), int((region == name).sum())))
    residual = pd.DataFrame(rows, columns=["region_id", "rate", "lo", "hi", "looks"])
    return Fit({"ais_hours": float(weight @ betas)}, residual)


def _rates(detections, weight) -> np.ndarray:
    """Grid midpoints covering every residual rate these detections allow, whatever the known layer explains."""
    upper = gamma.ppf(1 - 1e-9, 1 + detections, scale=1 / weight)
    return (np.arange(_GRID) + 0.5) * upper / _GRID


def _summary(density: np.ndarray, r: np.ndarray, interval: float) -> tuple[float, float, float]:
    """(mean, lo, hi) of a density on grid midpoints r; its cdf is reached at each step's upper edge."""
    tails = [(1 - interval) / 2, (1 + interval) / 2]
    lo, hi = np.interp(tails, density.cumsum(), r + r[0])
    return float(density @ r), float(lo), float(hi)


def residual_rates(
    place, y, known_rate, seen, n_places: int, interval: float, prior_rate: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rate, lo, hi) of the residual at each place once the known layer is fitted. One entry per look: place is
    0 .. n_places - 1, known_rate the known layer's activity, seen is exposure x p_detect. Same prior as fit; a place
    with no looks gets the prior back."""
    place, y, known_rate = np.asarray(place), np.asarray(y, float), np.asarray(known_rate, float)
    weight = np.bincount(place, seen, n_places) + 1 / prior_rate
    r = _rates(np.bincount(place, y, n_places)[:, None], weight[:, None])
    log_density = -weight[:, None] * r
    hit = y > 0
    np.add.at(log_density, place[hit], np.log(known_rate[hit, None] + r[place[hit]]) * y[hit, None])
    density = np.exp(log_density - logsumexp(log_density, axis=1, keepdims=True))
    rate, lo, hi = np.array([_summary(d, x, interval) for d, x in zip(density, r, strict=True)]).T
    return rate, lo, hi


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
            "mu_known": model.beta["ais_hours"] * looks["ais_hours"] * seen,
            "mu_residual": rate.reindex(_region_of(looks, regions)).to_numpy() * seen,
        },
        index=looks.index,
    )

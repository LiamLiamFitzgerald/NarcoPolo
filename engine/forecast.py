"""Layer 6, the forecast (engine/forecast, #612): what a full radar look at each cell is expected to see on each of the
next days. Known layers go forward by a cell's usual AIS hours, the residual by its rate and the time of year.

For planning only, never for the maps or the evidence. A cell's residual starts from its region's and from what the
cells around it hold (#609), so a busy neighbourhood explains part of its own hotspot. That predicts better on every
coast tried, and is just what a test for unusual places must not do.
"""

from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from core.grid import FINE, centroid
from core.split import Split
from engine import layers
from engine.looks import views


def neighbours(place, y, known_rate, seen, xy: np.ndarray) -> np.ndarray:
    """Per place, the residual rate its neighbours suggest: theirs averaged with weights that fall off with distance,
    its own count left out. How fast they fall off is the distance under which each place's count is most likely given
    the others'. One average place's worth of looks at the sea's mean keeps a lonely place defined.

    place: 0 .. len(xy) - 1 per look. xy: centres in metres. Known-answer test: test_forecast.py."""
    n = len(xy)
    looks = np.bincount(place, seen, n)
    left = np.maximum(np.bincount(place, y, n) - np.bincount(place, known_rate * seen, n), 0.0)
    sea, one = left.sum() / looks.sum(), looks.mean()
    if sea == 0:
        raise ValueError("the known layers explain every detection: nothing left to share")
    apart = ((xy[:, None] - xy[None]) ** 2).sum(axis=2)

    def suggest(log_m: float) -> np.ndarray:
        w = np.exp(-apart / (2 * np.exp(2 * log_m)))
        np.fill_diagonal(w, 0.0)
        return (w @ left + sea * one) / (w @ looks + one)

    def loss(log_m: float) -> float:
        mean = suggest(log_m)
        shape, _ = layers.learn_prior(place, y, known_rate, seen, n, mean)
        return -layers.log_likelihood(place, y, known_rate, seen, n, mean, shape)

    # from one cell to the width of the sea
    bounds = np.log(FINE), np.log(max(float(np.ptp(xy, axis=0).max()), 2.0 * FINE))
    best = minimize_scalar(loss, bounds=bounds, method="bounded", options={"xatol": 0.05})
    return suggest(float(best.x))  # pyright: ignore[reportAttributeAccessIssue]


def cell_rates(
    model: layers.Fit, looks: pd.DataFrame, regions: pd.Series, interval: float
) -> pd.DataFrame:
    """rate, lo, hi of each cell's residual on a day of average season, indexed as regions. Its prior mean is halfway
    (geometrically) between its region's rate and its neighbours'; how hard it pulls is learned (layers.learn_prior)."""
    at = pd.Series(range(len(regions)), index=regions.index)
    wave = layers.season(model, looks)
    place = looks["cell_id"].map(at).to_numpy()
    seen = (looks["exposure"] * looks["p_detect"]).to_numpy(float) * wave
    data = (
        place,
        looks["y"].to_numpy(float),
        layers.known_rate(model, looks).to_numpy() / wave,
        seen,
    )
    xy = np.array([centroid(c) for c in regions.index])
    region = regions.map(model.residual.set_index("region_id")["rate"]).to_numpy(float)
    mean = np.sqrt(region * neighbours(*data, xy))
    shape, _ = layers.learn_prior(*data, len(at), mean)
    rate, lo, hi = layers.residual_rates(*data, len(at), interval, mean, shape)
    return pd.DataFrame({"rate": rate, "lo": lo, "hi": hi}, index=regions.index)


def ahead(
    looks: pd.DataFrame,
    regions: pd.Series,
    models: dict[str, layers.Fit],
    split: Split,
    interval: float,
    days: int,
) -> pd.DataFrame:
    """engine/forecast rows: per view, cell and each of the `days` days from the cutoff on, the detections a full look
    (exposure and p_detect 1) is expected to hold. residual_lo and residual_hi are the interval of the rate, not of the
    count of one look. looks: before the cutoff only; models: engine.judge's."""
    split.assert_train(looks)
    out = []
    for view, seen in views(looks).items():
        model = models[view]
        cells = cell_rates(model, seen, regions, interval)
        usual = seen.groupby("cell_id")[list(model.beta)].mean().reindex(regions.index)
        known = usual @ pd.Series(model.beta) + pd.Series(regions.index, regions.index).map(
            model.fixed
        ).fillna(0.0)
        for k in range(days):
            day = split.cutoff + timedelta(days=k)
            wave = layers.season(model, pd.DataFrame({"date": [day]}))[0]
            out.append(
                pd.DataFrame(
                    {
                        "view": view,
                        "cell_id": regions.index,
                        "date": day,
                        "known": known.to_numpy(),
                        "residual": (cells["rate"] * wave).to_numpy(),
                        "residual_lo": (cells["lo"] * wave).to_numpy(),
                        "residual_hi": (cells["hi"] * wave).to_numpy(),
                    }
                )
            )
    return pd.concat(out, ignore_index=True)

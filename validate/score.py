"""The held-out scoreboard (#567): does a model fitted on the first year of looks predict the second?

`python -m validate.score [cutoff ...]` (make score) reads engine/looks, fits every entry of MODELS on the looks before
the cutoff and scores the rest. To score a new model, add one entry to MODELS: a function of the training looks, the
test looks (without their detections), the regions and the split, returning the expected detections of each test look.

The score is the Poisson log-likelihood, sum of y log(mu) - mu. Differences between models come with an interval from
redrawing whole weeks, because looks of the same days share weather, traffic and satellites. The test looks keep their
AIS hours, so this asks "given that day's ships, how many boats does radar see", not what next year's traffic will be.
"""

import logging
import sys
from collections.abc import Callable, Mapping
from datetime import date
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, xlogy

import engine
from core import io
from core.config import load
from core.grid import parent
from core.split import Split
from engine import forecast, layers
from engine.looks import views
from forecast import ewma

log = logging.getLogger(__name__)
Model = Callable[[pd.DataFrame, pd.DataFrame, pd.Series, Split], np.ndarray]


def _seen(looks: pd.DataFrame) -> pd.Series:
    return looks["exposure"] * looks["p_detect"]


def _flat_rate(train: pd.DataFrame) -> float:
    return float(train["y"].sum() / _seen(train).sum())


def _shrunk(train: pd.DataFrame, place: pd.Series, prior_mean: pd.Series | float) -> pd.Series:
    """Rate per place, pulled towards prior_mean. How hard is fitted, not set: the gamma spread between places that
    makes the training totals most likely."""
    sums = pd.DataFrame({"y": train["y"], "seen": _seen(train)}).groupby(place).sum()
    y, seen, m = sums["y"], sums["seen"], prior_mean

    def loss(log_k: float) -> float:
        k, mu = np.exp(log_k), m * seen
        fit = gammaln(k + y) - gammaln(k) + k * np.log(k / (k + mu)) + xlogy(y, mu / (k + mu))
        return -float(fit.sum())

    # from "places have nothing in common" to "places are all alike"
    k = np.exp(minimize_scalar(loss, bounds=(-10, 10), method="bounded").x)  # pyright: ignore[reportAttributeAccessIssue]
    return (k + y) / (k / m + seen)


def flat(train: pd.DataFrame, test: pd.DataFrame, regions: pd.Series, split: Split) -> np.ndarray:
    split.assert_train(train)
    return (_flat_rate(train) * _seen(test)).to_numpy()


def _region_rate(train: pd.DataFrame, regions: pd.Series) -> pd.Series:
    return _shrunk(train, train["cell_id"].map(regions), _flat_rate(train))


def per_region(
    train: pd.DataFrame, test: pd.DataFrame, regions: pd.Series, split: Split
) -> np.ndarray:
    split.assert_train(train)
    return (test["cell_id"].map(regions).map(_region_rate(train, regions)) * _seen(test)).to_numpy()


def per_cell(
    train: pd.DataFrame, test: pd.DataFrame, regions: pd.Series, split: Split
) -> np.ndarray:
    """Each cell's own rate shrunk to its region's."""
    split.assert_train(train)
    cells = pd.Series(np.unique(train["cell_id"]))
    prior = cells.map(regions).map(_region_rate(train, regions)).set_axis(cells)
    return (test["cell_id"].map(_shrunk(train, train["cell_id"], prior)) * _seen(test)).to_numpy()


def ewma_forecast(
    train: pd.DataFrame, test: pd.DataFrame, regions: pd.Series, split: Split
) -> np.ndarray:
    """The old pipeline's benchmark, frozen at the cutoff. Made for a week ahead: its half-life is 23 days."""
    split.assert_train(train)
    cfg, _ = load(io.CONFIG_PATH)
    fine = pd.DataFrame(
        {
            "cell_id": train["cell_id"],
            "date": pd.to_datetime(train["date"]),
            "count": train["y"],
            "exposure": _seen(train),
        }
    )
    coarse = fine.assign(cell_id=fine["cell_id"].map(parent))
    coarse = coarse.groupby(["cell_id", "date"], as_index=False).sum()
    target = test.assign(exposure=_seen(test))
    return ewma(split, fine, coarse, target, cfg["ewma_delta"], cfg["ewma_min_se"]).to_numpy()


def _engine_fit(train: pd.DataFrame, regions: pd.Series, split: Split) -> layers.Fit:
    cfg, _ = load(io.CONFIG_PATH)
    e = cfg["engine"]
    return layers.fit(
        train, regions, split, cfg["interval"], e["residual_prior_rate"], list(e["known_layers"])
    )


def engine_regions(
    train: pd.DataFrame, test: pd.DataFrame, regions: pd.Series, split: Split
) -> np.ndarray:
    """The engine's model: known layers + one residual per region."""
    mu = layers.expected(_engine_fit(train, regions, split), test, regions)
    return mu.sum(axis=1).to_numpy()


def _engine_cells(
    train: pd.DataFrame, test: pd.DataFrame, regions: pd.Series, split: Split, by_region: bool
) -> np.ndarray:
    model = _engine_fit(train, regions, split)
    cfg, _ = load(io.CONFIG_PATH)
    at = pd.Series(range(len(regions)), index=regions.index)
    known = layers.known_rate(model, train)
    wave, later = layers.season(model, train), layers.season(model, test)
    looks = (train["cell_id"].map(at), train["y"], known / wave, _seen(train) * wave, len(at))
    mean = None
    if by_region:
        mean = regions.map(model.residual.set_index("region_id")["rate"]).to_numpy(float)
    shape, level = layers.learn_prior(*looks, mean)
    prior = level if mean is None else mean
    rate, _, _ = layers.residual_rates(*looks, cfg["interval"], prior, shape)
    return (
        (layers.known_rate(model, test) + rate[test["cell_id"].map(at)] * later) * _seen(test)
    ).to_numpy()


def engine_cells(
    train: pd.DataFrame, test: pd.DataFrame, regions: pd.Series, split: Split
) -> np.ndarray:
    """The same known layers + the residual the engine's map shows for each cell."""
    return _engine_cells(train, test, regions, split, by_region=False)


def engine_cells_by_region(
    train: pd.DataFrame, test: pd.DataFrame, regions: pd.Series, split: Split
) -> np.ndarray:
    """For forecasting only (#612): each cell's residual starts from its region's, so a hotspot can hide in it."""
    return _engine_cells(train, test, regions, split, by_region=True)


def engine_forecast(
    train: pd.DataFrame, test: pd.DataFrame, regions: pd.Series, split: Split
) -> np.ndarray:
    """engine.forecast's cell rates (#609, #612): region and neighbours together, told each day's AIS as the others are."""
    model = _engine_fit(train, regions, split)
    cells = forecast.cell_rates(model, train, regions, load(io.CONFIG_PATH)[0]["interval"])
    residual = test["cell_id"].map(cells["rate"]) * layers.season(model, test)
    return ((layers.known_rate(model, test) + residual) * _seen(test)).to_numpy()


MODELS: dict[str, Model] = {
    "one rate": flat,
    "rate per region": per_region,
    "rate per cell": per_cell,
    "EWMA": ewma_forecast,
    "engine": engine_regions,
    "engine, cell map": engine_cells,
    "engine, cells from region": engine_cells_by_region,
    "engine, forecast": engine_forecast,
}


def predict(
    looks: pd.DataFrame, regions: pd.Series, split: Split, models: Mapping[str, Model]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(test looks, expected detections per test look and model). A model never sees the test detections."""
    train, test = split.train(looks), split.test(looks)
    known = test["cell_id"].isin(set(train["cell_id"]))
    if not known.all():
        log.warning(
            "%d test looks are in cells never looked at before the cutoff; dropped", (~known).sum()
        )
        test = test[known]
    if test.empty:
        raise ValueError(f"no looks to score after {split.cutoff}")
    blind = test.drop(columns=["y", "y_no_ais", "y_fixed"], errors="ignore")
    mu = {
        name: np.asarray(model(train.copy(), blind.copy(), regions, split), float)
        for name, model in models.items()
    }
    for name, m in mu.items():
        if m.shape != (len(test),) or not (np.isfinite(m) & (m >= 0)).all():
            raise ValueError(f"model {name!r} must give one finite, non-negative value per look")
        if (m[test["y"] > 0] == 0).any():
            raise ValueError(f"model {name!r} calls a look impossible in which radar saw a boat")
    return test, pd.DataFrame(mu, index=test.index)


def table(
    test: pd.DataFrame,
    mu: pd.DataFrame,
    against: str,
    block_days: int,
    n_boot: int,
    interval: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """One row per model: actual and expected totals, log-likelihood, and its gain over model `against`.

    gain_lo, gain_hi redraw blocks of days. cells_lo, cells_hi redraw cells instead: far wider when a few cells make
    the whole gain. where_gain is the gain once every model's total is set to the actual one in each block. It only
    rewards knowing where and on which days the boats are, so a change in the satellites that lifts all counts can't
    move it.
    """
    day = pd.to_datetime(test["date"])
    block = ((day - day.min()).dt.days // block_days).to_numpy()
    y = test["y"].to_numpy(float)[:, None]
    hits = pd.DataFrame(xlogy(y, mu.to_numpy()), index=mu.index, columns=mu.columns)
    total = mu.groupby(block).sum()
    actual = test["y"].groupby(block).sum().to_numpy(float)[:, None]
    # predict refuses a zero where a boat was seen, so a block with total 0 has no boats and its factor doesn't matter
    where = hits.groupby(block).sum() + xlogy(actual, actual / total.mask(total == 0, 1))
    ll = hits - mu
    tails = [(1 - interval) / 2, (1 + interval) / 2]

    def bounds(score: pd.DataFrame) -> np.ndarray:
        """(lo, hi) per model. Models are redrawn together, so what they share cancels."""
        diff = score.sub(score[against], axis=0).to_numpy()
        draws = rng.multinomial(len(diff), np.full(len(diff), 1 / len(diff)), n_boot)
        return np.quantile(draws @ diff, tails, axis=0)

    out = pd.DataFrame({"actual": y.sum(), "expected": mu.sum(), "loglik": ll.sum()})
    out["gain"] = ll.sum() - ll[against].sum()
    out["gain_lo"], out["gain_hi"] = bounds(ll.groupby(block).sum())
    out["cells_lo"], out["cells_hi"] = bounds(ll.groupby(test["cell_id"].to_numpy()).sum())
    out["where_gain"] = where.sum() - where[against].sum()
    out["where_lo"], out["where_hi"] = bounds(where)
    return out.rename_axis("model")


def main(cutoffs: list[date]) -> None:
    cfg, _ = load(io.CONFIG_PATH)
    looks = io.read_stage("engine/looks")
    days = pd.to_datetime(looks["date"])
    first, last = days.min(), days.max()
    moved = pd.Timestamp(cfg["engine"]["gfw_tracks_moved"])
    halfway = (first + (last - first) / 2).date()
    for cutoff, (view, seen) in product(cutoffs or [halfway], views(looks).items()):
        split = Split(cutoff, test_days=(last.date() - cutoff).days + 1)
        regions = engine._regions(split.train(looks), cfg["engine"]["n_regions"], cfg["seed"])
        train = split.train(seen)
        test, mu = predict(seen, regions, split, MODELS)
        late = pd.to_datetime(test["date"]) >= moved
        for name, part in {"all": late | ~late, "old tracks": ~late, "new tracks": late}.items():
            if not part.any():
                continue
            print(
                f"\n{view} boats, fitted before {cutoff}, scored on {name}: {part.sum()} looked cell-days, "
                f"{test.loc[part, 'y'].sum() / _seen(test[part]).sum():.5f} boats per look "
                f"(training: {_flat_rate(train):.5f})"
            )
            scores = table(
                test[part],
                mu[part],
                "engine",
                cfg["validate"]["score_block_days"],
                cfg["engine"]["null_shuffles"],
                cfg["interval"],
                np.random.default_rng(cfg["seed"]),
            )
            print(f"gain over 'engine', in log-likelihood:\n{scores.round(1).to_string()}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main([date.fromisoformat(a) for a in sys.argv[1:]])

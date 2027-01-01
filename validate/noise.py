"""Noise test for engine v2 (docs/specs/engine.md, #566): how many places it flags when there is nothing to find.

Real looks, scrambled detections, then every step of the engine after the looks (engine.judge). Four scrambles:
- poisson: detections redrawn from the known layer plus one flat rate. Tests the code; must stay within the budget.
- clumps: the same expectation, but boats arrive in the groups the real ones come in (touching cells, same day).
- days: whole days swapped among days that looked at the same cells. Busy days stay busy, their dates mean nothing.
  One very busy day survives every swap, so the same region can flag *burst* in every sea: seas are not independent, and
  the interval is too narrow. Count the regions that flag, not the flags (#664).
- step: poisson, but every place sees more boats per look from the day the satellites' tracks moved, by as much as West
  Cork did against the same months a year before. Tests whether that change alone raises flags (#648).
Clumps and days test whether Poisson thresholds are good enough for real traffic (#559).

`uv run python -m validate.noise --runs 4 --seed 0` reads the stage engine/looks; a looser --per-region-year needs fewer runs.
"""

import argparse
from datetime import date

import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from core import io
from core.config import Config, load
from core.grid import FINE, centroid
from core.split import Split
from engine import judge, layers
from engine.looks import views
from validate.checks import wilson

NULLS = {
    "poisson": ("excess", "cluster", "burst", "spell", "recurrence"),
    "clumps": ("excess", "cluster", "burst", "spell", "recurrence"),
    # swapping days leaves every cell its real total, so excess and cluster would only repeat the real answer
    "days": ("burst", "spell", "recurrence"),
    "step": ("excess", "cluster", "burst", "spell", "recurrence"),
}


def flat_expectation(lk: pd.DataFrame, split: Split, cfg: Config) -> np.ndarray:
    """Expected detections per look if nothing is unusual anywhere: the fitted known layer plus one rate for the whole
    sea, with the sea's season. Not the fitted regional rates: a region above the sea's average is what `excess` looks for."""
    everywhere = pd.Series("sea", index=pd.unique(lk["cell_id"]))
    e = cfg["engine"]
    model = layers.fit(
        lk, everywhere, split, cfg["interval"], e["residual_prior_rate"], list(e["known_layers"])
    )
    return layers.expected(model, lk, everywhere).sum(axis=1).to_numpy()


def scramble(
    null: str, lk: pd.DataFrame, mu: np.ndarray, rng: np.random.Generator, moved: date
) -> pd.DataFrame:
    """The same looks with nothing to find in them, for every view. mu: flat_expectation of lk. moved: the day the
    satellites' tracks moved (config engine.gfw_tracks_moved).

    poisson leaves boats without an AIS match at random, as often as real ones; clumps and days move real boats, which
    keep their match."""
    if null == "days":
        return _swap_days(lk, rng)
    if null == "clumps":
        return lk.assign(**_clumps(lk, mu, rng))
    if null == "step":
        return lk.assign(**_step(lk, mu, rng, moved))
    y = rng.poisson(mu)
    out = lk.assign(y=y.astype(float))
    if "y_no_ais" in lk:
        known = lk["y_no_ais"].notna()
        share = lk["y_no_ais"].sum() / lk.loc[known, "y"].sum()
        out["y_no_ais"] = rng.binomial(y, share).astype(float)
    return out


def rise(y: pd.Series, mu: np.ndarray, day: pd.Series, moved: date) -> float:
    """How many times more boats per expected boat were seen from `moved` on than on the same days a year before, so
    that summer against winter does not count."""
    after = day >= pd.Timestamp(moved)
    year = pd.DateOffset(years=1)
    before = (day >= pd.Timestamp(moved) - year) & (day <= day.max() - year)
    if not (y[after].sum() and y[before].sum()):
        raise ValueError(f"no boats on both sides of {moved} in the same months: no step to copy")
    return float(y[after].sum() / mu[after].sum() / (y[before].sum() / mu[before].sum()))


def _step(
    lk: pd.DataFrame, mu: np.ndarray, rng: np.random.Generator, moved: date
) -> dict[str, np.ndarray]:
    """Detections per look, redrawn from mu with the real rise after `moved` in it; the total stays as expected. Boats
    with and without an AIS match rose differently, so each has its own."""
    day = pd.to_datetime(lk["date"])

    def draw(y: pd.Series) -> np.ndarray:
        level = mu * np.where(day >= pd.Timestamp(moved), rise(y, mu, day, moved), 1.0)
        return rng.poisson(level * y.sum() / level.sum()).astype(float)

    if "y_no_ais" not in lk:
        return {"y": draw(lk["y"])}
    dark = draw(lk["y_no_ais"].fillna(0.0))
    return {"y": dark + draw(lk["y"] - lk["y_no_ais"].fillna(0.0)), "y_no_ais": dark}


def _swap_days(lk: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Each day's looks, AIS hours and detections together, moved to the date of another day with the same cells."""
    cells = lk.groupby("date")["cell_id"].agg(frozenset)
    new = {}
    for _, same in cells.groupby(cells):
        new |= dict(zip(same.index, rng.permutation(same.index), strict=True))
    return lk.assign(date=lk["date"].map(new))


def _clumps(lk: pd.DataFrame, mu: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Detections per look (y, and y_no_ais if there) when the real groups of boats, drawn with replacement, land at
    random in proportion to mu. Boats of a group that land outside the day's looked cells go unseen."""
    names, code = np.unique(lk["cell_id"], return_inverse=True)
    cell = (np.array([centroid(c) for c in names]) // FINE).astype(int)[code]
    day = pd.to_datetime(lk["date"]).to_numpy().astype("datetime64[D]").astype(int)
    at = np.c_[day, cell]
    y = lk["y"].to_numpy()
    hit = np.flatnonzero(y)
    touching = KDTree(at[hit] * [2, 1, 1]).query_pairs(1, p=np.inf, output_type="ndarray")
    pairs = coo_array((np.ones(len(touching)), touching.T), shape=(len(hit), len(hit)))
    n, group = connected_components(pairs, directed=False)

    members = pd.Series(hit).groupby(group).agg(list)
    drawn = members.iloc[rng.integers(n, size=rng.poisson(mu.sum() * n / y.sum()))]
    anchor = rng.choice(len(lk), len(drawn), p=mu / mu.sum())
    moved = [at[m] - at[rng.choice(m)] + at[a] for m, a in zip(drawn, anchor, strict=True)]
    row = pd.MultiIndex.from_arrays(list(at.T)).get_indexer(
        pd.MultiIndex.from_arrays(list(np.concatenate(moved).T))
    )
    came = np.concatenate(drawn.to_list())[row >= 0]
    counts = [c for c in ("y", "y_no_ais") if c in lk]
    return {c: np.bincount(row[row >= 0], lk[c].to_numpy()[came], len(lk)) for c in counts}


def without_objects(lk: pd.DataFrame) -> pd.DataFrame:
    """The looks without the detections at listed fixed objects (#581): boats only, no buoys."""
    if "y_fixed" not in lk:
        return lk
    gone = {c: lk[c] - lk["y_fixed"] for c in ("y", "y_no_ais") if c in lk}
    return lk.assign(**gone, y_fixed=0.0)


def noise_test(
    lk: pd.DataFrame, split: Split, cfg: Config, null: str, runs: int, seed: int
) -> pd.DataFrame:
    """engine/evidence rows of `runs` scrambled seas, with the scramble's name and the run's number."""
    lk = without_objects(lk)
    mu = flat_expectation(lk, split, cfg)
    moved = date.fromisoformat(cfg["engine"]["gfw_tracks_moved"])
    out = []
    for run in range(runs):
        rng = np.random.default_rng([seed, run])
        world = scramble(null, lk, mu, rng, moved)
        found = judge(world, split, {**cfg, "seed": int(rng.integers(2**31))})[2]
        out.append(found[found["kind"].isin(NULLS[null])].assign(null=null, run=run))
    return pd.concat(out, ignore_index=True)


def rates(found: pd.DataFrame, target: float) -> pd.DataFrame:
    """Share of regions flagged per scramble, view and kind, with a 95% interval, beside the share the budget allows."""
    out = found.groupby(["null", "view", "kind"])["flag"].agg(["sum", "size"])
    ends = [wilson(int(k), int(n)) for k, n in out.itertuples(index=False)]
    out[["lo", "hi"]] = ends
    return out.assign(rate=out["sum"] / out["size"], target=target)


def target_rate(lk: pd.DataFrame, cfg: Config) -> float:
    """Chance flags the budget allows per region, view and kind over the days watched, as engine.judge shares it out."""
    days = pd.to_datetime(lk["date"])
    years = ((days.max() - days.min()).days + 1) / 365.25
    return (
        cfg["engine"]["false_alarms_per_region_year"]
        * years
        / len(NULLS["poisson"])
        / len(views(lk))
    )


if __name__ == "__main__":
    cfg = load(io.CONFIG_PATH)[0]
    engine = cfg["engine"]
    ask = argparse.ArgumentParser()
    ask.add_argument("--runs", type=int, required=True, help="scrambled seas per scramble")
    ask.add_argument("--seed", type=int, required=True)
    ask.add_argument("--nulls", nargs="+", choices=NULLS, default=list(NULLS))
    ask.add_argument(
        "--per-region-year", type=float, default=engine["false_alarms_per_region_year"]
    )
    ask.add_argument("--shuffles", type=int, default=engine["null_shuffles"])
    a = ask.parse_args()
    budget = {
        "false_alarms_per_region_year": a.per_region_year,
        "null_shuffles": a.shuffles,
        "null_finer": 1,
    }
    cfg = {**cfg, "engine": {**engine, **budget}}
    looks = io.read_stage("engine/looks")
    before = Split(cutoff=(pd.to_datetime(looks["date"]).max() + pd.Timedelta(days=1)).date())
    seas = [noise_test(looks, before, cfg, null, a.runs, a.seed) for null in a.nulls]
    print(rates(pd.concat(seas), target_rate(looks, cfg)).round(4).to_string())

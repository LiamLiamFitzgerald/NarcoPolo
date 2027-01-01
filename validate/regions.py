"""Which regions raise more flags than they should on days the model has not seen (#615, docs/specs/engine.md).

The engine's "normal" is learned before each cutoff and judged on the days after it, one period after another. Every
test may flag by chance at --rate, so each region has a known number of flags to expect. A region well above that has
a wrong normal or really is unusual; this table cannot tell which. Scrambled seas (validate.noise) go through the same
steps: they show what the counts look like when there is nothing to find.

`uv run python -m validate.regions --rate 0.05 --periods 4 --runs 10 --seed 0 --shuffles 199` reads engine/looks.
"""

import argparse
from datetime import date, timedelta

import numpy as np
import pandas as pd

import engine
from core import io
from core.config import Config, load
from core.crs import to_wgs84
from core.grid import centroid
from core.split import Split
from engine import evidence, layers
from engine.looks import views
from validate.checks import wilson
from validate.noise import flat_expectation, scramble, without_objects


def successive(looks: pd.DataFrame, periods: int) -> list[Split]:
    """The second half of the looks in equal periods, each to be judged by a model of everything before it. The first
    half only trains, as on the scoreboard."""
    days = pd.to_datetime(looks["date"])
    first, last = days.min().date(), days.max().date()
    start = first + (last - first) / 2
    length = (last - start).days // periods
    gap = Split(start).embargo_days
    return [
        Split(start + timedelta(days=k * length), test_days=length - gap) for k in range(periods)
    ]


def judge_ahead(
    lk: pd.DataFrame, regions: pd.Series, split: Split, cfg: Config, rate: float
) -> pd.DataFrame:
    """engine/evidence rows, as engine.judge makes them, for the looks of split's test days with the fit of its
    training days; each test flags by chance at `rate`. Plus boats and normal: detections seen and expected.

    The residuals are scaled together so the sea's total fits the test days: one number, so more satellites or a busy
    year everywhere is no region's flag, as `excess` already has it."""
    e = cfg["engine"]
    rng = np.random.default_rng(cfg["seed"])
    out = []
    for view, seen in views(lk).items():
        model = layers.fit(
            split.train(seen),
            regions,
            split,
            cfg["interval"],
            e["residual_prior_rate"],
            list(e["known_layers"]),
        )
        later = split.test(seen)
        mu = layers.expected(model, later, regions)
        lift = (later["y"].sum() - mu["mu_known"].sum()) / mu["mu_residual"].sum()
        if not lift > 0:
            raise ValueError(f"{view}: known layers alone expect more than was seen: no normal")
        mu["mu_residual"] *= lift
        found = evidence.table(
            later,
            regions,
            mu,
            e["periods_days"],
            e["fold_windows_days"],
            rate / evidence.chance_rate(later, 1.0),
            e["null_shuffles"],
            rng,
            e["same_day_reach_km"],
            view,
            e["null_finer"],
            layers.season(model, later),
        )
        sums = pd.DataFrame({"boats": later["y"], "normal": mu.sum(axis=1)})
        sums = sums.groupby(later["cell_id"].map(regions)).sum()
        out.append(found.join(sums, on="region_id").assign(lift=lift))
    return pd.concat(out, ignore_index=True).assign(cutoff=split.cutoff)


def replay(
    lk: pd.DataFrame, regions: pd.Series, splits: list[Split], cfg: Config, rate: float
) -> pd.DataFrame:
    """judge_ahead for every period. Listed objects are taken out first: an object's own rate is fitted to the days it
    is judged on, which held-out days do not have."""
    lk = without_objects(lk)
    return pd.concat([judge_ahead(lk, regions, s, cfg, rate) for s in splits], ignore_index=True)


def per_region(found: pd.DataFrame, regions: pd.Series, rate: float) -> pd.DataFrame:
    """One row per region: its centre, expected and actual flags with the 95% range of the actual rate (as counts),
    in how many periods it flagged, flags by kind, and boats seen and expected in the full view.

    too_often: the whole range is above the target, in more than one period; one period is an event, not a wrong
    normal. The range takes the tests as independent, and they are not quite: see how many regions of a scrambled sea
    end up on the list."""
    by = found.groupby("region_id")
    out = by["flag"].agg(tests="size", flags="sum")
    lo, hi = np.array(
        [wilson(int(k), int(n)) for n, k in out[["tests", "flags"]].itertuples(index=False)]
    ).T
    out.insert(1, "expected", out["tests"] * rate)
    out["lo"], out["hi"] = lo * out["tests"], hi * out["tests"]
    out["periods"] = found[found["flag"]].groupby("region_id")["cutoff"].nunique()
    out["periods"] = out["periods"].fillna(0).astype(int)
    out["too_often"] = (lo > rate) & (out["periods"] > 1)
    kinds = found.pivot_table(index="region_id", columns="kind", values="flag", aggfunc="sum")
    out = out.join(kinds[list(evidence.KINDS)].astype(int))
    once = found[(found["view"] == "all") & (found["kind"] == "excess")]
    out = out.join(once.groupby("region_id")[["boats", "normal"]].sum())
    xy = pd.DataFrame([centroid(c) for c in regions.index], index=regions.index).groupby(regions)
    middle = xy.mean().loc[out.index]
    lon, lat = to_wgs84(middle[0].to_numpy(), middle[1].to_numpy())
    out.insert(0, "lat", lat)
    out.insert(1, "lon", lon)
    return out.sort_values("flags", ascending=False)


def beside(table: pd.DataFrame, calm: list[pd.DataFrame]) -> pd.DataFrame:
    """per_region's table with its flags on scrambled seas: their mean per region, and how often chance gives any region
    that many. All regions of all seas together, or a few seas could not tell one in forty from one in a thousand."""
    drawn = pd.concat([c["flags"] for c in calm])
    got = np.array([(1 + int((drawn >= k).sum())) / (len(drawn) + 1) for k in table["flags"]])
    return table.assign(calm=drawn.groupby(level=0).mean(), chance=got)


if __name__ == "__main__":
    cfg = load(io.CONFIG_PATH)[0]
    ask = argparse.ArgumentParser()
    ask.add_argument("--rate", type=float, required=True, help="chance flags per test")
    ask.add_argument("--periods", type=int, required=True)
    ask.add_argument("--runs", type=int, required=True, help="scrambled seas to compare with")
    ask.add_argument("--seed", type=int, required=True)
    ask.add_argument("--null", choices=("poisson", "clumps"), default="clumps")
    ask.add_argument("--shuffles", type=int, default=cfg["engine"]["null_shuffles"])
    a = ask.parse_args()
    cfg = {**cfg, "engine": {**cfg["engine"], "null_shuffles": a.shuffles}}
    looks = io.read_stage("engine/looks")
    # from the cells' positions alone, so the same regions hold for every period
    regions = engine._regions(looks, cfg["engine"]["n_regions"], cfg["seed"])
    splits = successive(looks, a.periods)
    found = replay(looks, regions, splits, cfg, a.rate)
    print(found.groupby(["view", "cutoff"])[["lift"]].first().round(2).to_string())
    print(found.groupby(["view", "kind"])["flag"].agg(["sum", "size"]).to_string())
    table = per_region(found, regions, a.rate)

    looks = without_objects(looks)
    days = pd.to_datetime(looks["date"])
    mu = flat_expectation(looks, Split((days.max() + timedelta(days=1)).date()), cfg)
    moved = date.fromisoformat(cfg["engine"]["gfw_tracks_moved"])
    calm = []
    for run in range(a.runs):
        rng = np.random.default_rng([a.seed, run])
        sea = {**cfg, "seed": int(rng.integers(2**31))}
        world = scramble(a.null, looks, mu, rng, moved)
        calm.append(per_region(replay(world, regions, splits, sea, a.rate), regions, a.rate))
        print(
            f"{a.null} sea {run}: {calm[-1]['flags'].sum()} flags of {calm[-1]['tests'].sum()} tests, "
            f"{calm[-1]['too_often'].sum()} regions too often",
            flush=True,
        )
    print((beside(table, calm) if calm else table).round(3).to_string())

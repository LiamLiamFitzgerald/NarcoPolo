"""Two power questions. #574 (second half of this file): boats planted in engine v2's real looks, and how often the
engine finds them; `python -m validate.power --help`. #351 (first half): the older per-cell forecast test, below.

#351 power diagnostic: which cells can ever flag a small-boat surprise over the evaluation window.

The test is one cell against its own forecast (the baseline is given, not estimated), so the power is the exact
upper tail, not the two-sample `power_poisson_ratio_2indep`: under normal, a cell's window total X has mean
M = sum of mu over its observed cell-days and variance phi * M (negative binomial, Poisson when phi <= 1, as in
forecast's intervals). It flags when P(X >= x) <= alpha; power is P(flag) when the true rate is ratio * M.
Unobserved cells (no cell-day with exposure > 0) get NaN, never 0 power (principle 4).
"""

import argparse
import hashlib
import json
import logging
import os
from collections.abc import Mapping
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from shapely import contains_xy
from statsmodels.stats.proportion import proportion_confint

from core import io
from core.config import Config, load
from core.crs import to_utm, to_wgs84
from core.expected import KEY, scoring_rows
from core.grid import FINE, centroid
from core.split import Split
from core.stats import nb_sf
from engine import evidence, gfw, judge, layers, looks, sky

log = logging.getLogger(__name__)


def _sf(x: np.ndarray, mean: np.ndarray | float, phi: np.ndarray | float) -> np.ndarray:
    """P(X >= x), X with this mean and variance phi * mean."""
    return nb_sf(np.asarray(x, float) - 1, mean, phi)


def _power(M: np.ndarray, phi: np.ndarray, ratio: float, alpha: float) -> np.ndarray:
    """Exact power of the one-sided window-total test at level alpha; NaN where M is NaN or 0."""
    M, phi = np.broadcast_arrays(np.asarray(M, float), np.asarray(phi, float))
    out = np.full(M.shape, np.nan)
    ok = np.isfinite(M) & (M > 0)
    m, f = M[ok], phi[ok]
    # smallest x with P(X >= x) <= alpha: search upward from the median, bounded well past the tail
    hi = np.ceil(m + 40 * np.sqrt(np.maximum(f, 1) * m) + 40).astype(int)
    tails = [_sf(np.arange(h + 1), mi, fi) <= alpha for mi, fi, h in zip(m, f, hi, strict=True)]
    if not all(t.any() for t in tails):
        raise ValueError("power: critical count not found within the search bound")
    crit = np.array([np.argmax(t) for t in tails])
    out[ok] = _sf(crit, ratio * m, f)
    return out


def _window(dates: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Global settings: Monday of the ISO week three weeks before T's week, up to T (T = the last forecast day)."""
    T = pd.Timestamp(dates.max())
    return T - timedelta(days=T.weekday() + 21), T


def _power_table(
    expected: pd.DataFrame, observed: pd.DataFrame, alpha: float, ratios: list[float]
) -> pd.DataFrame:
    """Per 2 km cell: observed cell-days in the window, expected small-boat detections per cell-day, phi, and the
    power to flag each rate ratio. Cells with no observed cell-day have NaN mu and power."""
    e = scoring_rows(expected[expected["event_type"] == "dark_small"])
    if "fold" in e:
        e = e[e["fold"] == 0]  # live forecast = the evaluation window
    lo, hi = _window(e["date"])
    o = observed[(observed["event_type"] == "dark_small") & (observed["level"] == 2000)]
    o = o[(o["date"] >= lo) & (o["date"] <= hi)]
    m = o.merge(e[KEY + ["mu", "phi"]], on=KEY, how="left")
    seen = m[(m["exposure"] > 0) & m["mu"].notna()]
    g = seen.groupby("cell_id")
    t = pd.DataFrame({"cell_id": sorted(o["cell_id"].unique())}).set_index("cell_id")
    t["cell_days"] = g.size().reindex(t.index).fillna(0).astype(int)
    t["mu_per_day"] = g["mu"].mean().reindex(t.index)
    t["mu_window"] = g["mu"].sum().reindex(t.index).where(t["cell_days"] > 0)
    t["phi"] = g["phi"].mean().reindex(t.index)
    for r in ratios:
        t[f"power_rr{r:g}"] = _power(t["mu_window"].to_numpy(), t["phi"].to_numpy(), r, alpha)
    return t.reset_index()


def _power_block() -> dict[str, Any]:
    """reports/validation.json `power`: the per-cell table and the share of observed cells with power >= threshold."""
    v = load(io.CONFIG_PATH)[0]["validate"]
    ratios = [float(r) for r in v["power_rate_ratios"]]
    table = _power_table(
        io.read_stage("forecast/expected"),
        io.read_stage("aggregate/observed"),
        float(v["power_alpha"]),
        ratios,
    )
    seen = table["mu_window"].notna()
    share = {
        f"rr{r:g}": float((table.loc[seen, f"power_rr{r:g}"] >= v["power_min"]).mean())
        if seen.any()
        else None
        for r in ratios
    }
    # comparison runs: sim.baseline_rate boats per cell-day seen with each detection probability, over the
    # median number of observed cell-days per cell
    sim = load(io.CONFIG_PATH)[0]["sim"]
    days = float(table.loc[seen, "cell_days"].median()) if seen.any() else float("nan")
    scenarios = [
        {
            "p_detect": p,
            "mu_window": sim["baseline_rate"] * p * days,
            **{
                f"power_rr{r:g}": float(
                    _power(
                        np.array([sim["baseline_rate"] * p * days]),
                        np.array([1.0]),
                        r,
                        float(v["power_alpha"]),
                    )[0]
                )
                for r in ratios
            },
        }
        for p in sim["p_detect_scenarios"]
    ]
    return {
        "scenarios": scenarios,
        "alpha": v["power_alpha"],
        "power_min": v["power_min"],
        "n_cells": len(table),
        "n_observed_cells": int(seen.sum()),
        "share_with_power_at_least_min": share,  # over observed cells only
        "cells": table,
    }


# --- #574: plant boats in engine/looks and see what engine.judge finds -------------------------------------------------

# what Sea.test repeats; Sea checks it against judge
KINDS = evidence.KINDS
SPOTS = ("cluster", "spell", "recurrence")  # the kinds about a few cells, not the whole region
PLACES = ("quiet near shore", "quiet open sea", "ordinary", "busy")


def pass_times(lk: pd.DataFrame, split: Split, cfg: Config) -> pd.DataFrame:
    """row (position in lk) and time (days since lk's first day) of every pass behind each look.

    engine/looks adds a day's passes together and drops their hours, so they are recovered again with engine.gfw, from
    the same detections. GFW gives whole hours: a pass is put in the middle of its hour. Raises if a look has no pass."""
    e = cfg["engine"]
    if e["radar_source"] != "gfw":
        raise ValueError("pass hours are only recovered for engine.radar_source gfw")
    sar = pd.read_parquet(io.raw_root() / "gfw_sar.parquet", columns=["lon", "lat", "timestamp"])
    x, y = to_utm(sar["lon"].to_numpy(), sar["lat"].to_numpy())
    when = pd.to_datetime(sar["timestamp"], utc=True)
    dets = split.train(pd.DataFrame({"x_m": x, "y_m": y, "time_utc": when, "date": when.dt.date}))
    cells = io.read_stage("reference/cells")
    cells = cells.loc[(cells["level"] == FINE) & (cells["sea_frac"] > 0), "cell_id"].to_numpy()
    at = np.array([centroid(c) for c in cells])
    (x0, y0), (x1, y1) = at.min(axis=0) - e["gfw_margin_m"], at.max(axis=0) + e["gfw_margin_m"]
    dets = dets[dets["x_m"].between(x0, x1) & dets["y_m"].between(y0, y1)]
    found = gfw.passes(dets, e["gfw_swath_max_m"], date.fromisoformat(e["gfw_tracks_moved"]))
    rows = [
        pd.DataFrame({"cell_id": cells[contains_xy(area, at)], "date": day, "hour": hour})
        for day, hour, area in zip(found["date"], found["hour"], found["footprint"], strict=True)
    ]
    passes = pd.concat(rows, ignore_index=True)
    passes["date"] = pd.to_datetime(passes["date"])
    days = pd.DataFrame({"cell_id": lk["cell_id"], "date": pd.to_datetime(lk["date"])})
    days["row"] = np.arange(len(lk))
    out = days.merge(passes, on=["cell_id", "date"])
    if missing := len(lk) - out["row"].nunique():
        raise ValueError(f"{missing} looks have no recovered pass: engine/looks is from other data")
    day = (out["date"] - days["date"].min()).dt.days
    return pd.DataFrame({"row": out["row"], "time": day + (out["hour"] + 0.5) / 24})


def scenarios(p: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every plant asked about (config validate.plants), without the place."""
    base = {"shape": "regular", "boats": 1, "arrival": "any", "radar_sees": 1}
    some = [p["stay_h_other"]]
    regular = [
        {**base, "every_days": d, "stay_h": s, "arrival": a}
        for a, d, s in product(("any", "night"), p["periods_days"], p["stay_h"])
    ]
    more = [
        {**base, "every_days": d, "stay_h": s, "boats": b, "radar_sees": r}
        for b, r, d, s in product(p["boats"], p["radar_sees"], p["periods_days"], some)
        if (b == 1) != (r == 1)  # one boat that is always seen is in `regular`
    ]
    gathering = [
        {**base, "shape": "gathering", "every_days": np.nan, "stay_h": s, "boats": b, "weeks": 0}
        for b, s in product(p["gathering_boats"], some)
    ]
    stretch = [
        {**base, "shape": "stretch", "every_days": 1, "stay_h": s, "weeks": w}
        for w, s in product(p["stretch_weeks"], some)
    ]
    nothing = [
        {**base, "shape": "nothing", "every_days": np.nan, "stay_h": 0, "boats": 0, "weeks": 0}
    ]
    return nothing + regular + more + gathering + stretch


def night_quarters(first_day: pd.Timestamp, n_days: int, x_m: float, y_m: float) -> np.ndarray:
    """n_days x 96: is the sun down at the start of each quarter of an hour (UTC)?"""
    start = first_day.tz_localize("UTC")
    when = pd.Series(pd.date_range(start, periods=n_days * 96, freq="15min"))
    lon, lat = to_wgs84(x_m, y_m)
    return (sky.sun_altitude(when, lon, lat) < sky.HORIZON_DEG).reshape(n_days, 96)


def arrivals(
    plan: Mapping[str, Any], night: np.ndarray, jitter: float, rng: np.random.Generator
) -> np.ndarray:
    """When each visit begins, in days since the first look day. Each visit draws its own time of day."""
    n_days = len(night)
    if plan["shape"] == "regular":
        t = np.arange(rng.uniform(0, plan["every_days"]), n_days, plan["every_days"])
        day = np.floor(t + rng.uniform(-jitter, jitter, len(t)))
    else:
        length = max(1, round(7 * plan["weeks"]))
        day = rng.integers(0, n_days - length + 1) + np.arange(length)
    day = day[(day >= 0) & (day < n_days)].astype(int)
    allowed = night[day] if plan["arrival"] == "night" else np.ones((len(day), 96), bool)
    quarter = (allowed * rng.random(allowed.shape)).argmax(axis=1)
    return day + (quarter + rng.random(len(day))) / 96


def boats_seen(
    rows: np.ndarray,
    time: np.ndarray,
    start: np.ndarray,
    plan: Mapping[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """(boats radar adds to each look, visits a pass overlapped). rows, time: the look and moment of each pass over the
    cell; start: when each visit begins. Everything the satellite did not pass over during the visit is lost."""
    there = (time[:, None] >= start) & (time[:, None] <= start + plan["stay_h"] / 24)
    hits = rng.binomial(plan["boats"], plan["radar_sees"], there.shape) * there
    return np.bincount(rows, hits.sum(axis=1)), int(there.any(axis=0).sum())


class View:
    """One view of the looks (engine.looks.views) as judge fitted it, and evidence.table's tests of one region in it.

    The AIS weight, the season, the neighbours' good and bad days and the sea's clumpiness stay as fitted without the plant; the region's own average and the sea's
    average move with it. at: position in the full looks of each look of this view."""

    def __init__(
        self,
        name: str,
        looks: pd.DataFrame,
        regions: pd.Series,
        model: layers.Fit,
        cfg: Config,
        rate: float,
        store: dict,
    ):
        self.name, self.cfg, self.rate, self.store = name, cfg, rate, store
        self.at = looks.index.to_numpy()
        days = pd.to_datetime(looks["date"])
        self.day = (days - days.min()).dt.days.to_numpy()
        moon, e = sky.moon_clock(days), cfg["engine"]
        self.y = looks["y"].to_numpy(float)
        # detections at listed objects (#581)
        self.still = np.zeros(len(looks)) + np.asarray(looks.get("y_fixed", 0.0), float)
        self.seen = (looks["exposure"] * looks["p_detect"]).to_numpy(float)
        self.wave = layers.season(model, looks)
        mu = layers.expected(model, looks, regions)
        self.known, own = mu["mu_known"].to_numpy(), mu.sum(axis=1).to_numpy()
        self.ais_rate = (looks[list(model.beta)] @ pd.Series(model.beta)).to_numpy(float)
        self.model_rate = model.residual.set_index("region_id")["rate"]
        region = looks["cell_id"].map(regions).to_numpy(str)
        self.rows = {str(r): np.flatnonzero(region == r) for r in np.unique(region)}
        self.visits, self.returns = {}, {}
        self.cells = {}  # names, which of them each look is in, and centres, in evidence.table's order
        for r, at in self.rows.items():
            names, code = np.unique(looks["cell_id"].iloc[at].to_numpy(str), return_inverse=True)
            self.cells[r] = names, code, np.array([centroid(c) for c in names]).T
            spots = self.cells[r][2].T, code, self.day[at]
            self.visits[r] = evidence.Visits(*spots)
            self.returns[r] = evidence.Returns(
                *spots, e["periods_days"], e["fold_windows_days"], moon[at], e["new_moon_days"]
            )
        lk = pd.DataFrame({"region": region, "day": self.day, "y": self.y, "own": own})
        reach = e["same_day_reach_km"]
        on_day, self.clump = evidence.same_day_looks(lk, regions, reach)
        self.today = np.divide(on_day, own, out=np.ones(len(own)), where=own > 0)

    def _own(self, r: str, add: np.ndarray) -> np.ndarray:
        """Expected detections per look of region r from the known layers and the region's own average."""
        at, e = self.rows[r], self.cfg["engine"]
        moving = self.y[at] - self.still[at]

        def rate(y: np.ndarray) -> float:
            place = np.zeros(len(at), int)
            wave = self.wave[at]
            args = (self.ais_rate[at] / wave, self.seen[at] * wave, 1, self.cfg["interval"])
            return float(layers.residual_rates(place, y, *args, e["residual_prior_rate"])[0][0])

        moved = rate(moving + add) / rate(moving) if add.any() else 1.0
        return self.known[at] + self.model_rate[r] * moved * self.seen[at] * self.wave[at]

    def _sea_mean(self, r: str, n: float) -> np.ndarray:
        seen = self.seen * self.wave
        everywhere = max(0.0, (self.y.sum() + n - self.known.sum()) / seen.sum())
        return everywhere * seen[self.rows[r]]

    def _per_cell(self, r: str, values: np.ndarray) -> np.ndarray:
        """Sums per cell of region r without its listed objects, as evidence.table scans them."""
        return np.bincount(self.cells[r][1], values - self.still[self.rows[r]])

    def scores(self, r: str, add: np.ndarray) -> list[dict[str, Any]]:
        """evidence.table's scores for region r with `add` more detections per look."""
        at = self.rows[r]
        y, own, still = self.y[at] + add, self._own(r, add), self.still[at].sum()
        names, _, xy = self.cells[r]
        best = evidence.scan(xy[0], xy[1], self._per_cell(r, y), self._per_cell(r, own))
        on_day = own * self.today[at]
        stay = self.visits[r].best(y, on_day)
        turn = self.returns[r].best(y, on_day)
        excess = evidence.residual_llr(
            y.sum() - still, self.known[at].sum() - still, self._sea_mean(r, add.sum())
        )
        return [
            {"kind": "excess", "llr": excess},
            {"kind": "cluster", "llr": best.llr, "cells": " ".join(names[best.cells])},
            {"kind": "burst", "llr": evidence.burst(self.day[at], y, on_day).llr},
            {"kind": "spell", "llr": stay.llr, "cells": " ".join(names[stay.cells])},
            {
                "kind": "recurrence",
                "llr": turn.llr,
                "period_days": turn.period_days,
                "cells": " ".join(names[turn.cells]),
            },
        ]

    def excess_threshold(self, r: str, n: float) -> float:
        """Region r's excess threshold after n more detections."""
        at = self.rows[r]
        total = float((self.known[at] - self.still[at]).sum() + self._sea_mean(r, n).sum())
        return evidence.excess_threshold(total, self.rate, self.clump)

    def slow_threshold(self, r: str, kind: str, n: float) -> float:
        """The cluster, burst, spell or recurrence threshold of region r once a plant has added about n detections."""
        ladder = 2.0 ** np.arange(12)
        step = int(ladder[np.abs(np.log(ladder / n)).argmin()])
        key = (self.name, r, kind, step)
        if key not in self.store:
            at, e = self.rows[r], self.cfg["engine"]
            add = np.zeros(len(at))
            add[self.ais_rate[at].argmin()] = step
            own, day = self._own(r, add), self.day[at]
            which = [self.cfg["seed"], list(self.rows).index(r), KINDS.index(kind), step]
            draw = (self.rate, e["null_shuffles"], np.random.default_rng(which))
            if kind == "cluster":
                x, y = self.cells[r][2]
                bar = evidence.scan_threshold(x, y, self._per_cell(r, own), *draw)
            elif kind == "spell":
                bar = self.visits[r].threshold(
                    self.y[at] + add, own * self.today[at], *draw, self.clump
                )
            elif kind == "burst":
                bar = evidence.burst_threshold(
                    day, self.y[at] + add, own * self.today[at], *draw, self.clump
                )
            else:
                bar = self.returns[r].threshold(
                    self.y[at] + add, own * self.today[at], *draw, self.clump
                )
            self.store[key] = bar
        return self.store[key]


class Sea:
    """The real looks as the engine judged them, and a fast answer to "what if these boats had been there too?".

    A full engine.judge takes a minute or two. A plant changes one region, so `test` scores only that region (View).
    Thresholds depend on the plant only through how many boats it adds, so the slow ones are redrawn once per region,
    kind and number of boats (to the nearest power of 2) and kept in `store`. Building a Sea checks that it repeats
    judge's scores exactly without a plant, and raises if the engine has changed; `--check` compares whole plants.
    Planted boats carry no AIS, so every view counts them."""

    def __init__(self, lk: pd.DataFrame, passes: pd.DataFrame, split: Split, cfg: Config):
        self.lk, self.split, self.cfg = lk.reset_index(drop=True), split, cfg
        self.regions, models, self.base = judge(self.lk, split, cfg)
        days = pd.to_datetime(lk["date"])
        self.first, self.n_days = days.min(), (days.max() - days.min()).days + 1
        seen = looks.views(self.lk)
        budget = cfg["engine"]["false_alarms_per_region_year"] / len(seen)
        rate = budget * self.n_days / 365.25 / len(KINDS)
        self.store: dict[tuple, float] = {}  # (view, region, kind, boats added): threshold
        self.views = {
            v: View(v, f, self.regions, models[v], cfg, rate, self.store) for v, f in seen.items()
        }
        self.passes = {
            cell: (g["row"].to_numpy(), g["time"].to_numpy())
            for cell, g in passes.groupby(lk["cell_id"].to_numpy()[passes["row"]])
        }
        self.already = {str(r): _records(g) for r, g in self.base.groupby("region_id")}
        self.highest = self.base.groupby(["view", "kind"])["threshold"].max().to_dict()
        self._agrees_with_judge()

    def _agrees_with_judge(self) -> None:
        for r, theirs in self.already.items():
            ours = {
                (name, q["kind"]): q["llr"]
                for name, v in self.views.items()
                if r in v.rows
                for q in v.scores(r, np.zeros(len(v.rows[r])))
            }
            if sorted((q["view"], q["kind"]) for q in theirs) != sorted(ours) or any(
                not np.isclose(q["llr"], ours[q["view"], q["kind"]], rtol=1e-6, atol=1e-6)
                for q in theirs
            ):
                raise ValueError(
                    f"the fast path no longer repeats engine.judge (region {r}): the engine has changed, so update "
                    "validate.power.View to match evidence.table"
                )

    def with_boats(self, added: np.ndarray) -> pd.DataFrame:
        """The looks with the plant in them, for a full engine.judge."""
        return self.lk.assign(
            **{c: self.lk[c] + added for c in ("y", "y_no_ais") if c in self.lk.columns}
        )

    def test(self, cell: str, added: np.ndarray) -> list[dict[str, Any]]:
        """evidence.table's rows for the region of `cell` with the plant in it."""
        r, out = str(self.regions[cell]), []
        for name, v in self.views.items():
            if r not in v.rows:
                continue
            add = added[v.at[v.rows[r]]]
            n = add.sum()
            before = {q["kind"]: q for q in self.already[r] if q["view"] == name}
            for q in v.scores(r, add) if n else before.values():
                kind = q["kind"]
                bar = before[kind]["threshold"]
                # a redraw is slow: skip it where it cannot matter, under half the old threshold or over twice any region's
                clear = q["llr"] < bar / 2 or q["llr"] > 2 * self.highest[name, kind]
                if kind == "excess":
                    bar = v.excess_threshold(r, n)
                elif n and not clear:
                    bar = v.slow_threshold(r, kind, n)
                out.append({**q, "view": name, "threshold": bar, "flag": q["llr"] > bar})
        return out

    def verdict(self, cell: str, rows: list[dict[str, Any]], every_days: float) -> dict[str, Any]:
        """What a run says about a spot that it did not say without the plant. A flag counts if its region holds the
        spot; for cluster and spell, if one of its cells is the spot or touches it."""
        r = str(self.regions[cell])
        old = {(q["view"], q["kind"]) for q in self.already[r] if q["flag"] and _covers(q, cell)}
        near = [q for q in rows if (q["view"], q["kind"]) not in old and _covers(q, cell)]
        new = [q for q in near if q["flag"]]
        whole = int((self.regions == r).sum())
        size = [len(q["cells"].split()) if q["kind"] in SPOTS else whole for q in new]
        periods = [q["period_days"] for q in new if q["kind"] == "recurrence"]
        return {
            "found": bool(new),
            **{k: any(q["kind"] == k for q in new) for k in KINDS},
            **{f"in_{v}": any(q["view"] == v for q in new) for v in self.views},
            "covered_without_plant": bool(old),
            # best score as a share of its threshold: 1 or more is a flag, just under 1 a near miss
            "score_over_threshold": max((q["llr"] / q["threshold"] for q in near if q["threshold"] > 0), default=0.0),
            "period_found": periods[0] if periods else np.nan,
            "period_right": any(abs(p - every_days) < 0.5 for p in periods),  # to the nearest day
            "cells_to_search": min(size, default=np.nan),
        }  # fmt: skip


def _records(rows: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(k): v for k, v in row.items()} for row in rows.to_dict("records")]


def _covers(row: Mapping[str, Any], cell: str) -> bool:
    if row["kind"] not in SPOTS:
        return True
    if not row["cells"]:  # a region without two boats near each other has no spell
        return False
    here = np.array([int(v) for v in cell.split("_")[1:]])
    group = np.array([[int(v) for v in c.split("_")[1:]] for c in row["cells"].split()])
    return bool((np.abs(group - here).max(axis=1) <= 1).any())


def places(lk: pd.DataFrame, dist_coast_m: pd.Series, p: Mapping[str, Any]) -> dict[str, list[str]]:
    """Looked-at cells by kind of place, from the boats radar really saw there (all looks) and distance to land."""
    boats = lk.groupby("cell_id")["y"].sum()
    near = dist_coast_m.reindex(boats.index) <= p["near_shore_m"]
    busy, quiet = boats > p["ordinary_max_boats"], boats == 0
    groups = (quiet & near, quiet & ~near, ~quiet & ~busy, busy)
    return {k: sorted(boats.index[g]) for k, g in zip(PLACES, groups, strict=True)}


def plant(
    sea: Sea, plan: Mapping[str, Any], cells: list[str], night: np.ndarray, jitter: float, rng
) -> tuple[str, np.ndarray, dict[str, Any]]:
    """One plant at a random cell: (cell, detections added per look, what was planted)."""
    cell = str(rng.choice(cells))
    start = arrivals(plan, night, jitter, rng)
    hits, seen = boats_seen(*sea.passes[cell], start, plan, rng)
    added = np.zeros(len(sea.lk))
    added[: len(hits)] = hits
    return cell, added, {"cell_id": cell, "visits": len(start), "visits_seen": seen, "boats_added": added.sum()}  # fmt: skip


def summary(plants: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """The tidy table: share of plants found per scenario and place, with its 95% Wilson interval."""
    rows = []
    for key, g in plants.groupby(by, dropna=False):
        n, k = len(g), int(g["found"].sum())
        lo, hi = proportion_confint(k, n, method="wilson")
        spot = g[list(SPOTS)].any(axis=1)
        spot_lo, spot_hi = proportion_confint(int(spot.sum()), n, method="wilson")
        missed, rhythm = g.loc[~g["found"], "score_over_threshold"], g[g["recurrence"]]
        rows.append(
            dict(zip(by, key, strict=True))
            | {"plants": n, "found": k / n, "lo": lo, "hi": hi}
            # cluster and spell point at the spot; the others name a whole region
            | {"at_the_spot": spot.mean(), "spot_lo": spot_lo, "spot_hi": spot_hi}
            | {kind: g[kind].mean() for kind in KINDS if kind != "cluster"}
            | {c: g[c].mean() for c in g if str(c).startswith("in_")}
            | {
                "visits": g["visits"].mean(),
                "visits_seen": g["visits_seen"].mean(),
                "boats_added": g["boats_added"].mean(),
                "never_seen": (g["visits_seen"] == 0).mean(),
                "period_right_if_recurrence": rhythm["period_right"].mean(),
                "missed_score_over_threshold": missed.median(),
                "km2_to_search": g["cells_to_search"].median() * (FINE / 1000) ** 2,
                "covered_without_plant": g["covered_without_plant"].mean(),
            }
        )
    return pd.DataFrame(rows)


ASKED = ["shape", "every_days", "weeks", "boats", "stay_h", "arrival", "radar_sees"]


def _main(a: argparse.Namespace) -> None:
    cfg = load(io.CONFIG_PATH)[0]
    p = cfg["validate"]["plants"]
    lk = io.read_stage("engine/looks").reset_index(drop=True)
    split = Split(cutoff=(pd.to_datetime(lk["date"]).max() + pd.Timedelta(days=1)).date())
    cells = io.read_stage("reference/cells")
    dist = cells[cells["level"] == FINE].set_index("cell_id")["dist_coast_m"]
    sea = Sea(lk, pass_times(lk, split, cfg), split, cfg)
    # a new engine, config, seed or looks gets a folder of its own, so old answers are never mixed in
    asked = json.dumps([p, cfg["engine"], cfg["seed"], a.seed], default=str)
    stamp = hashlib.sha256(asked.encode())
    for f in (lk, sea.base):
        stamp.update(pd.util.hash_pandas_object(f.astype({"date": str} if "date" in f else {})).to_numpy().tobytes())  # fmt: skip
    out = Path(os.environ.get("NARCO_REPORTS", io.ROOT / "reports")) / "power" / stamp.hexdigest()[:12]  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    groups = places(lk, dist, p)
    print(f"{out}: places " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()))
    bars = out / "thresholds.jsonl"
    if bars.exists():
        rows = [json.loads(line) for line in bars.read_text().splitlines()]
        sea.store.update({tuple(key): bar for *key, bar in rows})
    xy = np.array([centroid(c) for c in np.unique(lk["cell_id"])]).mean(axis=0)
    night = night_quarters(sea.first, sea.n_days, *xy)
    jobs = list(enumerate(product(scenarios(p), PLACES)))

    if a.check or a.chance:
        _check(sea, out, [j for _, j in jobs], groups, night, p["jitter_days"], a)
        return
    part, of = (int(v) for v in a.part.split("/"))
    for i, (plan, place) in jobs[part - 1 :: of]:
        file = out / f"plants-{i:03d}.parquet"
        if file.exists():
            continue
        rows = []
        for rep in range(p["reps"]):
            rng, known = np.random.default_rng([a.seed, i, rep]), set(sea.store)
            cell, added, what = plant(sea, plan, groups[place], night, p["jitter_days"], rng)
            said = sea.verdict(cell, sea.test(cell, added), plan["every_days"])
            rows.append({**plan, "place": place, "dist_coast_m": dist[cell], **what, **said})  # fmt: skip
            with bars.open("a") as f:
                f.writelines(json.dumps([*k, sea.store[k]]) + "\n" for k in sea.store if k not in known)  # fmt: skip
        pd.DataFrame(rows).to_parquet(file.with_suffix(".part"))
        file.with_suffix(".part").rename(file)
    files = sorted(out.glob("plants-*.parquet"))
    print(f"{len(files)} of {len(jobs)} scenarios done")
    plants = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    plants = plants.reindex(columns=pd.unique(np.array([*ASKED, *plants.columns])))
    table = summary(plants, ["place", *ASKED])
    table.to_csv(out / "power.csv", index=False)
    print(
        "Upper bound: every boat present during a pass counts as detected, unless radar_sees < 1. Plants stand only "
        f"where GFW can report a boat, never within {cfg['engine']['gfw_blind_m']} m of shore."
    )
    print(table.round(2).to_string(index=False))


def _check(sea: Sea, out: Path, jobs, groups, night, jitter: float, a) -> None:
    """a.check full engine runs, each with a random plant radar saw, beside the fast answer; and a.chance full runs with
    nothing planted and other redraws: how often a place is flagged that was not."""
    file = out / "check.jsonl"
    done = [json.loads(x) for x in file.read_text().splitlines()] if file.exists() else []
    for i in range(sum(d["planted"] for d in done), a.check):
        rng = np.random.default_rng([a.seed, 10**6, i])
        while True:
            plan, place = jobs[rng.integers(len(jobs))]
            cell, added, what = plant(sea, plan, groups[place], night, jitter, rng)
            if added.any():
                break
        full = judge(sea.with_boats(added), sea.split, sea.cfg)[2]
        full = _records(full[full["region_id"] == sea.regions[cell]])
        answers = {
            name: sea.verdict(cell, rows, plan["every_days"])
            for name, rows in (("full", full), ("fast", sea.test(cell, added)))
        }
        done.append({"planted": True, "place": place, **plan, **what, **answers})
        with file.open("a") as f:
            f.write(json.dumps(done[-1], default=float) + "\n")
    for i in range(sum(not d["planted"] for d in done), a.chance):
        full = judge(sea.lk, sea.split, {**sea.cfg, "seed": sea.cfg["seed"] + 1 + i})[2]
        rows = {str(r): _records(g) for r, g in full.groupby("region_id")}
        new = {
            place: float(np.mean([sea.verdict(c, rows[str(sea.regions[c])], np.nan)["found"] for c in cells]))
            for place, cells in groups.items()
        }  # fmt: skip
        done.append({"planted": False, "new_flag_share": new})
        with file.open("a") as f:
            f.write(json.dumps(done[-1]) + "\n")
    both = pd.DataFrame([d for d in done if d["planted"]])
    for what in ("found", *KINDS) if len(both) else ():
        full, fast = (np.array([v[what] for v in both[w]], bool) for w in ("full", "fast"))
        print(f"{what}: full {full.sum()}, fast {fast.sum()}, same answer {(full == fast).sum()} of {len(both)}")  # fmt: skip
    chance = pd.DataFrame([d["new_flag_share"] for d in done if not d["planted"]])
    print("nothing planted, share of places newly flagged, by run:\n" + chance.round(3).to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ask = argparse.ArgumentParser(description="Plant boats in engine/looks; how often are they found? (#574)")  # fmt: skip
    ask.add_argument("--seed", type=int, required=True)
    ask.add_argument("--part", default="1/1", help="run a share of the scenarios, e.g. 2/4; finished ones are kept")  # fmt: skip
    ask.add_argument("--check", type=int, default=0, help="instead: N full engine runs beside the fast path")  # fmt: skip
    ask.add_argument("--chance", type=int, default=0, help="instead: N full engine runs with nothing planted")  # fmt: skip
    _main(ask.parse_args())

"""Publicly reported cases against the engine (#642). The judging rule was written before any result: docs/specs/engine.md,
"Reported cases".

`python -m validate.cases` scores every case of validate/reported_cases.csv that lies in the current area, from the stages
engine/maps, engine/looks and reference/cells, prints the table and writes reports/case_scores.csv.
`python -m validate.cases a/case_scores.csv b/case_scores.csv` pools the areas into one test.

A percentile is the share of comparable places (or days) the reported one beats, ties counting half: 50 is chance.
A high one means "unusual there", never that an event was seen."""

import os
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree
from scipy.stats import irwinhall, rankdata

from core import io
from core.config import load
from core.crs import to_utm
from core.grid import FINE, centroid
from engine.looks import views

CASES = Path(__file__).with_name("reported_cases.csv")
VIEW = "no_ais"  # the boats that matter here do not broadcast; fixed before any result
SCORES = ["engine", "boats", "near_coast"]  # the engine's map, then the two simple rivals


def cell_scores(maps: pd.DataFrame, looks: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """One row per trusted cell: position, distance to coast, looks and the three scores. Cells radar hardly saw have no
    row, so they are never counted as quiet."""
    m = maps[(maps["view"] == VIEW) & (maps["season"] == "all") & maps["trusted"]]
    m = m.set_index("cell_id")
    seen = views(looks)[VIEW].groupby("cell_id")["y"].agg(["sum", "size"]).loc[m.index]
    coast = cells.set_index("cell_id")["dist_coast_m"].loc[m.index]
    xy = np.array([centroid(c) for c in m.index])
    return pd.DataFrame(
        {
            "x_m": xy[:, 0],
            "y_m": xy[:, 1],
            "dist_coast_m": coast,
            "looks": seen["size"],
            "engine": m["residual_rate"],
            "boats": seen["sum"] / seen["size"],
            "near_coast": -coast,
        }
    )


def percentile(value: float, others: np.ndarray) -> float:
    return float(100 * ((others < value).mean() + (others == value).mean() / 2))


def place(x: float, y: float, radius_m: float, sea: pd.DataFrame, n_controls: int) -> dict:
    """How the reported disc ranks among discs of the same size centred on other cells: `<score>` against the
    n_controls most alike in distance to coast and looks, `<score>_any` against all of the area. Empty if no trusted
    cell lies in the disc."""
    xy = sea[["x_m", "y_m"]].to_numpy()
    tree = KDTree(xy)
    own = tree.query_ball_point([x, y], radius_m)
    if not own:
        return {}
    away = np.hypot(*(xy - [x, y]).T) > radius_m
    columns = ["dist_coast_m", "looks", *SCORES]
    values = sea[columns].to_numpy(float)
    here = values[own].mean(axis=0)
    discs = np.array([values[i].mean(axis=0) for i in tree.query_ball_point(xy[away], radius_m)])
    if len(discs) < n_controls:
        raise ValueError(f"only {len(discs)} other places in the area, {n_controls} wanted")
    # alike by rank, so metres and looks weigh the same
    ranks = np.c_[rankdata(np.r_[here[0], discs[:, 0]]), rankdata(np.r_[here[1], discs[:, 1]])]
    alike = np.argsort(np.hypot(*(ranks[1:] - ranks[0]).T), kind="stable")[:n_controls]
    out = {"cells": len(own), "looks": here[1], "dist_coast_km": here[0] / 1000}
    for k, name in enumerate(SCORES, start=2):
        out[name] = percentile(here[k], discs[alike, k])
        out[f"{name}_any"] = percentile(here[k], discs[:, k])
    return out


def day(looks: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp) -> dict:
    """Boats without AIS per look in the reported days and the day before (a landing in the small hours starts then),
    against every other stretch as long at the same cells. looks: the disc's, of one view."""
    start = first - timedelta(days=1)
    n = (last - start).days + 1
    daily = looks.groupby(pd.to_datetime(looks["date"]))["y"].agg(["sum", "size"])
    if daily.empty:
        return {"day_looks": 0}
    daily = daily.reindex(
        pd.date_range(min(daily.index.min(), start), max(daily.index.max(), last)), fill_value=0
    )
    runs = daily.rolling(n).sum().dropna()  # labelled by its last day
    boats, seen = runs["sum"].to_numpy(), runs["size"].to_numpy()
    offset = (pd.DatetimeIndex(runs.index) - last).days.to_numpy()
    own = int(np.flatnonzero(offset == 0)[0])
    if seen[own] == 0:
        return {"day_looks": 0}
    other = (np.abs(offset) >= n) & (seen > 0)
    return {
        "day_looks": int(seen[own]),
        "day_boats": float(boats[own]),
        "day": percentile(float(boats[own] / seen[own]), boats[other] / seen[other]),
    }


def score(
    cases: pd.DataFrame, sea: pd.DataFrame, looks: pd.DataFrame, n_controls: int
) -> pd.DataFrame:
    """One row per case with a trusted cell in its disc; the others are not in this area."""
    seen, rows = views(looks)[VIEW], []
    x, y = to_utm(cases["lon"], cases["lat"])
    xy = sea[["x_m", "y_m"]].to_numpy()
    for c, cx, cy in zip(cases.to_dict("records"), x, y, strict=True):
        radius_m = c["radius_km"] * 1000
        found = place(float(cx), float(cy), radius_m, sea, n_controls)
        if not found:
            continue
        if pd.notna(c["date_from"]):
            disc = sea.index[np.hypot(*(xy - [cx, cy]).T) <= radius_m]
            found |= day(
                seen[seen["cell_id"].isin(disc)],
                pd.Timestamp(c["date_from"]),
                pd.Timestamp(c["date_to"]),
            )
        rows.append({k: c[k] for k in ("id", "event", "kind", "lat", "lon", "radius_km")} | found)
    return pd.DataFrame(rows)


def groups(cases: pd.DataFrame) -> np.ndarray:
    """Cases whose discs touch share boats and patrols: one group, one vote."""
    lat = np.radians(cases["lat"].to_numpy())
    # flat distances are good to about 1% at the few tens of km that matter here
    km_n = 111.2 * np.subtract.outer(cases["lat"].to_numpy(), cases["lat"].to_numpy())
    km_e = 111.2 * np.subtract.outer(cases["lon"].to_numpy(), cases["lon"].to_numpy())
    km = np.hypot(km_n, km_e * np.cos(np.add.outer(lat, lat) / 2))
    r = cases["radius_km"].to_numpy()
    return connected_components(coo_array(km <= np.add.outer(r, r)))[1]


def pooled(scored: pd.DataFrame, column: str) -> tuple[int, float, float]:
    """(independent places, mean percentile, chance of a mean this high if reported places were like any other).

    Cases in a group are averaged. That mean is treated as one uniform draw, which is cautious: averages vary less."""
    use = scored[scored[column].notna()] if column in scored else scored.iloc[:0]
    if use.empty:
        return 0, np.nan, np.nan
    each = use[column].groupby(groups(use)).mean() / 100
    n = len(each)
    return n, float(100 * each.mean()), float(irwinhall(n).sf(each.sum()))


def summary(scored: pd.DataFrame) -> str:
    lines = []
    for event, rows in scored.groupby("event"):
        for column in [*SCORES, *(f"{s}_any" for s in SCORES), "day"]:
            n, mean, p = pooled(rows, column)
            lines.append(f"{event:8} {column:14} places {n:2}  mean {mean:5.1f}  p {p:.3f}")
    return "\n".join(lines)


def main(files: list[str]) -> None:
    if files:
        scored = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    else:
        cells = io.read_cells()
        looks = io.read_stage("engine/looks")
        sea = cell_scores(io.read_stage("engine/maps"), looks, cells[cells["level"] == FINE])
        n_controls = load(io.CONFIG_PATH)[0]["validate"]["case_controls"]
        scored = score(pd.read_csv(CASES), sea, looks, n_controls)
        if scored.empty:
            sys.exit("no reported case lies in this area's looked sea")
        out = Path(os.environ.get("NARCO_REPORTS", io.ROOT / "reports")) / "case_scores.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(out, index=False)
    print(scored.drop(columns=["lat", "lon"]).round(1).to_string(index=False))
    print(summary(scored))


if __name__ == "__main__":
    main(sys.argv[1:])

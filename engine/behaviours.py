"""What boats do and where: hours per cell, period and behaviour (engine/behaviours), and the connected shapes that hold
most of each behaviour (engine/shapes). Run it with `python -m engine.behaviours`.

A behaviour is a vessel type and what it was doing: stopped, slow or under way, by AIS speed. This is a map, and an
input for regions (#595). Nothing here enters the model's fit: splitting hours by speed did not help it (#603).
"""

import logging
import re
from collections.abc import Sequence
from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.ndimage import label

from core import io
from core.config import load
from core.grid import FINE, centroid
from core.split import Split

log = logging.getLogger(__name__)


def run(split: Split) -> None:
    """Build engine/behaviours and engine/shapes from the AIS days before split.cutoff."""
    cfg = load(io.CONFIG_PATH)[0]["engine"]["behaviours"]
    if unset := sorted(k for k, v in cfg.items() if v is None):
        raise ValueError(f"config engine.behaviours keys not decided yet: {', '.join(unset)}")
    name = "reference/presence_2km"
    presence = split.train(io.read_stage(name))
    cells, found = build(presence, cfg["speed_cuts_kn"], cfg["period_days"], cfg["shape_share"])
    io.write_stage("engine/behaviours", cells, io.read_provenance(name))
    io.write_stage("engine/shapes", found, io.read_provenance(name))
    log.info("%d shapes, %d identities", len(found), found["shape_id"].nunique())


def build(
    presence: pd.DataFrame, speed_cuts_kn: Sequence[float], period_days: int, share: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The engine/behaviours and engine/shapes frames from reference/presence_2km rows of any vessel type.

    Periods are period_days long and start on the first day of data, so a later run keeps the earlier shapes and ids.
    The last one is usually shorter: `days` counts the days with AIS data. Known-answer tests: test_behaviours.py.
    """
    if not (presence["hours"] > 0).any():
        raise ValueError("no AIS presence hours to map")
    if period_days < 1 or not 0 < share < 1:
        raise ValueError(f"need period_days >= 1 and 0 < share < 1, got {period_days}, {share}")
    day = pd.to_datetime(presence["date"])
    k = (day - day.min()).dt.days // period_days
    days = day.groupby(k).nunique()
    if missing := sorted(set(range(k.max() + 1)) - set(days.index)):
        raise ValueError(f"periods {missing} have no AIS data at all: unknown, not empty")

    activity = {b: _activity(b, speed_cuts_kn) for b in presence["speed_bin"].unique()}
    rows = presence.assign(period=k, activity=presence["speed_bin"].map(activity))
    keys = ["period", "vessel_type", "activity", "cell_id"]
    cells = rows[rows["hours"] > 0].groupby(keys)[["hours"]].sum().reset_index()
    xy = {c: centroid(c) for c in cells["cell_id"].unique()}
    cells[["x_m", "y_m"]] = [xy[c] for c in cells["cell_id"]]
    cells["shape_id"] = None
    out = []
    behaviour = cells["vessel_type"] + "-" + cells["activity"]
    for name, index in cells.groupby(behaviour).groups.items():
        for row, members in _follow(cells.loc[index], str(name), share, len(days)):
            cells.loc[members, "shape_id"] = row["shape_id"]
            out.append(row)
    found = pd.DataFrame(out)
    step = found.groupby("shape_id")[["x_m", "y_m"]].diff()  # an id never skips a period
    found["moved_m"] = np.hypot(step["x_m"], step["y_m"])
    found["days"] = found["period"].map(days)
    start = [(day.min() + timedelta(days=period_days * i)).date() for i in days.index]
    for frame in (cells, found):
        frame.insert(0, "period_start", frame.pop("period").map(dict(enumerate(start))))
    return cells.drop(columns=["x_m", "y_m"]), found


def _activity(speed_bin: str, cuts: Sequence[float]) -> str:
    """stopped, slow or under_way for a GFW speed label."""
    stopped, under_way = cuts
    lo, hi = speed_range(speed_bin)
    if hi <= stopped:
        return "stopped"
    if lo >= under_way:
        return "under_way"
    if lo >= stopped and hi <= under_way:
        return "slow"
    raise ValueError(f"speed_bin {speed_bin!r} straddles a cut-off in {list(cuts)}")


def speed_range(speed_bin: str) -> tuple[float, float]:
    """Knots (from, to) of a GFW speed label: "<2", "2-4", "8+" or ">25"."""
    parts = re.fullmatch(
        r"<(?P<top>\d+)|(?P<lo>\d+)-(?P<hi>\d+)|>(?P<over>\d+)|(?P<plus>\d+)\+", speed_bin
    )
    if not parts:
        raise ValueError(f"unknown speed_bin label {speed_bin!r}")
    lo = float(parts["lo"] or parts["over"] or parts["plus"] or 0)
    return lo, float(parts["hi"] or parts["top"] or "inf")


def _pieces(c: pd.DataFrame, share: float) -> np.ndarray:
    """Per row: which connected piece of the smallest set of cells holding `share` of the hours it is in, 0 for none.
    Cells touch at an edge or a corner, so a diagonal lane is one piece."""
    order = np.lexsort((c["cell_id"], -c["hours"]))
    hours = c["hours"].to_numpy()[order]
    top = order[hours.cumsum() - hours < share * hours.sum()]
    ix, iy = ((c[a] - c[a].min()).to_numpy(float).astype(int) // FINE for a in ("x_m", "y_m"))
    grid = np.zeros((ix.max() + 1, iy.max() + 1), bool)
    grid[ix[top], iy[top]] = True
    pieces, _ = label(grid, np.ones((3, 3)))  # pyright: ignore[reportGeneralTypeIssues]
    return pieces[ix, iy]


def _follow(
    mine: pd.DataFrame, name: str, share: float, n_periods: int
) -> list[tuple[dict, pd.Index]]:
    """One behaviour's shapes in every period, each with the rows of `mine` it covers.

    A shape keeps the id of the shape it shares most cells with in the period before. `before` and `after` say how sure
    that is: "same" when each overlaps only the other, "ambiguous" when either overlaps several (a split, a merge, or
    both), else "appeared" / "vanished": not there one period earlier / later. A place that comes back gets a new id.
    Both are None at the ends of the data, where there is nothing to compare with.
    """
    out: list[tuple[dict, pd.Index]] = []
    old: dict[str, set[str]] = {}
    last: dict[str, dict] = {}
    n = 0
    for period in range(n_periods):
        c = mine[mine["period"] == period]
        groups = [g for i, g in c.groupby(_pieces(c, share)) if i] if len(c) else []
        groups.sort(key=lambda g: -g["hours"].sum())
        now = [set(g["cell_id"]) for g in groups]
        shared = {(o, i): len(old[o] & s) for o in old for i, s in enumerate(now) if old[o] & s}
        ids: dict[int, str] = {}
        for o, i in sorted(shared, key=lambda pair: (-shared[pair], pair)):
            if i not in ids and o not in ids.values():
                ids[i] = o
        clear = {
            pair for pair in shared if sum(o == pair[0] or i == pair[1] for o, i in shared) == 1
        }
        for o, row in last.items():
            mates = [pair for pair in shared if pair[0] == o]
            row["after"] = _match(mates, clear, "vanished")
        old, last = {}, {}
        for i, g in enumerate(groups):
            if i not in ids:
                n += 1
                ids[i] = f"{name}-{n}"
            mates = [pair for pair in shared if pair[1] == i]
            hours = g["hours"].sum()
            row = {
                "period": period,
                "vessel_type": g["vessel_type"].iloc[0],
                "activity": g["activity"].iloc[0],
                "shape_id": ids[i],
                "cells": len(g),
                "hours": hours,
                "share": hours / c["hours"].sum(),
                "x_m": (g["x_m"] * g["hours"]).sum() / hours,
                "y_m": (g["y_m"] * g["hours"]).sum() / hours,
                "before": _match(mates, clear, "appeared") if period else None,
                "after": None,
            }
            old[ids[i]], last[ids[i]] = now[i], row
            out.append((row, g.index))
    return out


def _match(mates: list, clear: set, none: str) -> str:
    if not mates:
        return none
    return "same" if mates[0] in clear else "ambiguous"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(Split(cutoff=io.read_snapshot()["T"] + timedelta(days=1)))

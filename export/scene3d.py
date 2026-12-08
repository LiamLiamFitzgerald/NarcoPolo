"""The dashboard's 3D view (#409, split out in #446): grid, known areas, land, outliers, sites, events
with their activity labels, links and routes, in km from the grid origin."""

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry.base import BaseGeometry

from export.sites import _UNUSUAL_U, _fisheries_candidates, _flag_or_none, _num

# --- 3D scene (#409) ----------------------------------------------------------------------------------
# Display settings, not statistics: how many days the replay covers (Liam, 29 Nov, #409) and how far the land
# outline is simplified (the 250 m of the spec's sea raster, so the scene's coast is no finer than the routes').
_SCENE_DAYS = 21
_SCENE_SIMPLIFY_M = 250
# The only activity labels the scene may carry: hypotheses worded per the language rule, never findings.
ACTIVITIES = (
    "Pattern consistent with a drop-off",
    "Pattern consistent with unusual dark fishing",
    "Routine (harbour / anchorage / lane)",
    "Unexplained",
)
# match/events event type -> the radar size class behind it (p4.size_*_max_px) or the AIS slowdown
_EVENT_TYPE = {"dark_small": "small", "dark_medium": "medium", "slowdown": "slowdown"}


class _Grid:
    """The 2 km cells as a grid: origin at the lower-left corner of the lowest cells, positions in km."""

    def __init__(self, fine: pd.DataFrame):
        b = fine.geometry.bounds
        self.x0, self.y0 = float(b.minx.min()), float(b.miny.min())
        self.ix = ((b.minx - self.x0) / 2000).round().astype(int).to_numpy()
        self.iy = ((b.miny - self.y0) / 2000).round().astype(int).to_numpy()
        self.nx, self.ny = int(self.ix.max()) + 1, int(self.iy.max()) + 1
        self.cell = {(i, j): c for i, j, c in zip(self.ix, self.iy, fine["cell_id"], strict=True)}

    def km(self, x: Any, y: Any) -> list[float]:
        return [round((float(x) - self.x0) / 1000, 2), round((float(y) - self.y0) / 1000, 2)]

    def ij(self, x: Any, y: Any) -> tuple[int, int]:
        return int((float(x) - self.x0) // 2000), int((float(y) - self.y0) // 2000)


def _known_cells(
    fine: pd.DataFrame, grid: _Grid, piers: pd.DataFrame
) -> dict[tuple[int, int], str]:
    """Grid cell -> what makes it routine: a port zone, an anchorage, a shipping lane (reference/cells) or a pier."""
    known: dict[tuple[int, int], str] = {}
    for col, word in (
        ("lane", "shipping lane"),
        ("anchorage", "anchorage"),
        ("port_zone", "harbour"),
    ):
        for i, j in zip(grid.ix[fine[col].to_numpy()], grid.iy[fine[col].to_numpy()], strict=True):
            known[(int(i), int(j))] = word
    for g in piers.geometry:
        known.setdefault(grid.ij(g.x, g.y), "pier")
    return known


def _land_km(land: BaseGeometry | None, grid: _Grid) -> list[list[list[float]]]:
    """Land outlines (exterior rings) clipped to the grid, in km from the grid origin."""
    if land is None:
        return []
    from shapely.geometry import box

    clip = land.intersection(
        box(grid.x0, grid.y0, grid.x0 + grid.nx * 2000, grid.y0 + grid.ny * 2000)
    )
    clip = clip.simplify(_SCENE_SIMPLIFY_M)
    polys = getattr(clip, "geoms", [clip])
    return [
        [grid.km(x, y) for x, y in p.exterior.coords]
        for p in polys
        if p.geom_type == "Polygon" and not p.is_empty
    ]


def _event_activity(
    e: dict,
    known: dict[tuple[int, int], str],
    grid: _Grid,
    sites: pd.DataFrame,
    links: pd.DataFrame,
    fish: dict[tuple[str, date], dict],
    t: date,
    p6: dict,
) -> tuple[str, str, str | None]:
    """(activity, why, site id) for one match/events row, from the pipeline's own fields only:
    a small boat within p6.link_radius_m of a site, 0 to p6.link_days days after a slowdown that P6 gave a
    link score L > 0 (fuse/links) -> drop-off pattern; the slowdown behind such a link -> drop-off pattern;
    a fishing-size vessel with no AIS in a fuse/fisheries cell-week that is flagged or in a closed area ->
    fishing pattern; inside a known area (harbour, anchorage, lane, pier cell) -> routine, even when linked
    (ships stop there routinely; the link is named in `why`); else unexplained."""
    kind, day = _EVENT_TYPE[e["event_type"]], e["time_utc"].date()
    no_ais = "with no AIS" if e["ais_checked"] else "(AIS not checked)"  # #435: gridded GFW SAR
    radius, lag_max = float(p6["link_radius_m"]), int(p6["link_days"])
    best = None
    if kind in ("small", "slowdown") and len(sites):
        dist = np.hypot(sites["x_m"].to_numpy() - e["x_m"], sites["y_m"].to_numpy() - e["y_m"])
        for k in np.flatnonzero(dist <= radius):
            sid = str(sites["site_id"].iat[int(k)])
            ls = links[links["site_id"] == sid]
            lag = np.array([(day - (t - timedelta(days=int(a)))).days for a in ls["age_days"]])
            ok = (lag == 0) if kind == "slowdown" else (lag >= 0) & (lag <= lag_max)
            if ok.any():
                L = ls["L"].to_numpy(float)
                j = int(np.argmax(np.where(ok, L, -1)))
                if best is None or L[j] > best[2]:
                    best = (sid, dist[k], float(L[j]), int(lag[j]))
        if best and grid.ij(e["x_m"], e["y_m"]) not in known:
            sid, d, link, lag = best
            if kind == "slowdown":
                why = (f"Ship slowed {d / 1000:.1f} km from site {sid}; small boats were seen nearby within "
                       f"{lag_max} days (link score L = {link:.2f})")  # fmt: skip
            else:
                why = (f"Small boat {no_ais} {d / 1000:.1f} km from site {sid}, {lag} day(s) after a ship "
                       f"slowed there (link score L = {link:.2f})")  # fmt: skip
            return ACTIVITIES[0], why, str(sid)
    ij = grid.ij(e["x_m"], e["y_m"])
    if kind == "medium" and not e["matched"]:
        monday = day - timedelta(days=day.weekday())
        f = fish.get((grid.cell.get(ij, ""), monday))
        if f is not None:
            parts = [f"Fishing-size vessel {no_ais}"]
            if f["in_closed_area"] is True:
                parts.append("inside a closed or protected area")
            parts.append(
                f"dark fishing in this cell this week is {f['y_fish']:.1f}× normal "
                f"({f['count']:.1f} vs {f['mu']:.2f} expected{', flagged' if f['flag'] else ''})"
            )
            return ACTIVITIES[1], "; ".join(parts), None
    if ij in known:
        note = (
            f"; also within {radius / 1000:.0f} km of site {best[0]} after a linked slowdown"
            if best
            else ""
        )
        return ACTIVITIES[2], f"Inside a known {known[ij]}{note}", (best[0] if best else None)
    if kind == "slowdown":
        mins = e.get("duration_min")
        span = "" if mins is None or pd.isna(mins) else f" for {float(mins):.0f} min"
        return (
            ACTIVITIES[3],
            f"Ship slowed{span} away from known areas, with no small-boat link",
            None,
        )
    return (
        ACTIVITIES[3],
        ("No AIS" if e["ais_checked"] else "AIS not checked")
        + "; away from known areas, not linked to a slowdown or a flagged fishing cell",
        None,
    )


def _scene3d(
    f: dict[str, pd.DataFrame],
    events: pd.DataFrame | None,
    fish: pd.DataFrame | None,
    plan: dict,
    land: BaseGeometry | None,
    t: date,
    cfg: Any,
) -> dict:
    """Everything the dashboard's 3D view draws (#409), in km from the grid origin. Every label comes from
    stage-file fields; the browser only places and colours them. Unknown values are None, never 0."""
    ref = f["reference/cells"]
    fine = ref[ref["level"] == 2000].reset_index(drop=True)
    grid = _Grid(fine)
    start = t - timedelta(days=_SCENE_DAYS - 1)
    t0 = pd.Timestamp(start, tz="UTC")
    in_window = lambda d: (d >= start) & (d <= t)

    ex = f["forecast/expected"]
    if "fold" in ex.columns:
        ex = ex[ex["fold"].fillna(0) == 0]
    ex = ex[in_window(pd.to_datetime(ex["date"]).dt.date)]
    mu = ex.groupby(["cell_id", "event_type"])["mu"].mean()
    fc = f["fuse/cells"]
    fc = fc[in_window(pd.to_datetime(fc["date"]).dt.date)]
    u = fc.groupby("cell_id")["U"].max()
    cells = [
        [int(i), int(j), _num(sf), _num(mu.get((c, "slowdown"))), _num(mu.get((c, "dark_small"))), _num(u.get(c))]
        for i, j, c, sf in zip(grid.ix, grid.iy, fine["cell_id"], fine["sea_frac"], strict=True)
    ]  # fmt: skip

    known = _known_cells(fine, grid, f["reference/piers"])
    centre = fine.set_index("cell_id").geometry.centroid
    known_areas = [
        {"kind": k, **dict(zip(("x", "y"), grid.km(centre[c].x, centre[c].y), strict=True))}
        for c, k in ((c, known.get(ij)) for ij, c in grid.cell.items())
        if k in ("harbour", "anchorage")
    ] + [
        {"kind": "pier", "id": str(r["pier_id"]), **dict(zip(("x", "y"), grid.km(r["geometry"].x, r["geometry"].y), strict=True))}
        for r in f["reference/piers"].to_dict("records")
    ]  # fmt: skip
    lanes = [grid.km(centre[c].x, centre[c].y) for c in fine.loc[fine["lane"], "cell_id"]]

    flagged = fc[
        fc["U"].notna() & (fc["bh_flag"] | (fc["U"] >= _UNUSUAL_U))
    ]  # NaN U: unscored (#439)
    outliers = []
    for c, g in flagged.groupby("cell_id"):
        top = g.loc[g["U"].idxmax()]
        p = centre[c]
        outliers.append({
            "cell_id": str(c), **dict(zip(("x", "y"), grid.km(p.x, p.y), strict=True)),
            "U": _num(top["U"]), "bh_flag": bool(g["bh_flag"].any()), "event_type": str(top["event_type"]),
            "days": int(g["date"].nunique()), "known": known.get(grid.ij(p.x, p.y)),
        })  # fmt: skip
    outliers.sort(key=lambda o: -(o["U"] or 0))

    sdf = f["fuse/sites"]
    top_n = int(cfg.get("patrol", {}).get("top_sites", 15))
    site_rows = [
        {"id": str(r["site_id"]), "lens": "dropoff", "x_m": r["x_m"], "y_m": r["y_m"], "S": _num(r["S"]),
         "bh_flag": bool(r["bh_flag"]), "reasons": [str(x) for x in r["reasons"]]}
        for r in sdf.sort_values("S", ascending=False).head(top_n).to_dict("records")
    ]  # fmt: skip
    fish_cells: dict[tuple[str, date], dict] = {}
    if fish is not None:
        for r in _fisheries_candidates(fish, t, top_n).to_dict("records"):
            p = centre.get(r["cell_id"])
            if p is not None:
                site_rows.append({"id": str(r["cell_id"]), "lens": "fisheries", "x_m": p.x, "y_m": p.y, "S": None,
                                  "bh_flag": bool(r["flag"]), "reasons": [str(x) for x in r["reasons"]]})  # fmt: skip
        for r in fish.to_dict("records"):
            if r["flag"] or r["in_closed_area"] is True:
                key = (str(r["cell_id"]), pd.Timestamp(r["week"]).date())
                fish_cells[key] = {
                    "flag": bool(r["flag"]), "in_closed_area": _flag_or_none(r["in_closed_area"]),
                    "y_fish": float(r["y_fish"]), "count": float(r["count"]), "mu": float(r["mu"]),
                }  # fmt: skip
    sites = [
        {k: v for k, v in s.items() if k not in ("x_m", "y_m")}
        | dict(zip(("x", "y"), grid.km(s["x_m"], s["y_m"]), strict=True))
        | {"rank": n + 1, "known": known.get(grid.ij(s["x_m"], s["y_m"]))}
        for n, s in enumerate(site_rows)
    ]

    links = f["fuse/links"]
    links = links[links["L"] > 0]
    out_events, arcs = [], []
    if events is not None:
        ev = events[
            (events["time_utc"] >= t0) & (events["time_utc"] < t0 + pd.Timedelta(days=_SCENE_DAYS))
        ]
        for e in ev.sort_values("time_utc").to_dict("records"):
            activity, why, sid = _event_activity(
                e, known, grid, sdf, links, fish_cells, t, cfg["p6"]
            )
            xy = grid.km(e["x_m"], e["y_m"])
            tt = round((e["time_utc"] - t0).total_seconds() / 86400, 3)
            out_events.append({
                "t": tt, "time": e["time_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"), "x": xy[0], "y": xy[1],
                "type": _EVENT_TYPE[e["event_type"]], "ais": bool(e["matched"]) if e["ais_checked"] else None, "activity": activity, "why": why,
            })  # fmt: skip
            if sid is not None and e["event_type"] != "slowdown":
                s = sdf.loc[sdf["site_id"] == sid].iloc[0]
                arcs.append({"site": sid, "from": grid.km(s["x_m"], s["y_m"]), "to": xy, "t": tt})

    return {
        "grid": {"nx": grid.nx, "ny": grid.ny, "cell_km": 2, "origin_m": [grid.x0, grid.y0]},
        "window": {"from": start.isoformat(), "to": t.isoformat(), "days": _SCENE_DAYS},
        "cells": cells,
        "land": _land_km(land, grid),
        "sites": sites,
        "known": known_areas,
        "lanes": lanes,
        "outliers": outliers,
        "events": out_events,
        "links": arcs,
        "routes": {a: [grid.km(s["x_m"], s["y_m"]) for s in st] for a, st in plan.items()},
        # no stage file gives future radar passes, so `passes` is left out rather than guessed
    }

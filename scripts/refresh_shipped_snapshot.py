"""Bring dashboard/snapshot.json (the shipped demo snapshot, #440) up to the fields export now writes (#441):
export.dashboard_extras (place names, site kinds, the unusual threshold) and meta.planner (patrol.planner_hours).
The plans are then re-timed on meta.planner's hours, closed at the base as patrol writes them, and meta.figures'
plan hours recounted, so every screen reads one trip length (#512).
The shipped file has no stage files behind it, so the sea for the ship hours is its own basemap land, rasterised
at patrol's 250 m. Usage: uv run python -m scripts.refresh_shipped_snapshot [dashboard/snapshot.json]"""

import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import label
from shapely import make_valid, transform, unary_union
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

import export
import patrol
from core import io
from core.config import load
from core.crs import to_utm

SHIPPED = Path(__file__).parents[1] / "dashboard" / "snapshot.json"


def land_utm(snap: dict) -> BaseGeometry | None:
    """The snapshot's land features (WGS 84) in UTM metres; None when it has none."""
    land = [
        make_valid(shape(f["geometry"]))  # the simplified coast can touch itself
        for f in snap["basemap"]["features"]
        if f["properties"].get("kind") == "land"
    ]
    if not land:
        return None
    return transform(unary_union(land), lambda xy: np.column_stack(to_utm(xy[:, 0], xy[:, 1])))


def sea_from_land(land: BaseGeometry, region: dict) -> patrol._Sea:
    """Sea = not land and joined to the open sea, over the region's box, at patrol.SEA_RES_M; row 0 is the
    southern edge, as in patrol."""
    xs, ys = to_utm(
        [region["lon_min"], region["lon_max"], region["lon_min"], region["lon_max"]],
        [region["lat_min"], region["lat_min"], region["lat_max"], region["lat_max"]],
    )
    res = float(patrol.SEA_RES_M)
    x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    w, h = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
    north_up = rasterize(
        [(land, 1)], out_shape=(h, w), transform=from_origin(x0, y0 + h * res, res, res)
    )
    sea = np.flipud(np.asarray(north_up)) == 0
    # keep the open sea only: a lake or a gap the simplified coast closes off would catch a pier or the base
    # snapped to it, and every leg from there would read unreachable
    parts = np.asarray(label(sea)[0], dtype=np.int64)  # pyright: ignore[reportIndexIssue]
    if parts.max() > 1:
        sea = parts == int(np.argmax(np.bincount(parts.ravel())[1:])) + 1
    return patrol._Sea(sea, x0, y0, res)


def upgrade(snap: dict) -> dict:
    """In place: dashboard_extras, and meta.planner over the plan's base, the piers and every site."""
    land = land_utm(snap)
    if land is None:
        raise ValueError("the snapshot has no land: ship hours by sea cannot be worked out")
    export.dashboard_extras(snap, land, load(io.CONFIG_PATH)[0])
    base = next(st[0] for st in snap["plan"].values() if st)
    points = [
        ("base", base),
        *((f"pier:{p['id']}", p) for p in snap["piers"]),
        *((f"{s['lens']}:{s['id']}", s) for s in snap["sites"]),
    ]
    nodes = []
    for k, p in points:
        x, y = to_utm(p["lon"], p["lat"])
        nodes.append({"key": k, "x_m": float(x), "y_m": float(y)})
    snap["meta"]["planner"] = patrol.planner_hours(
        nodes, sea_from_land(land, snap["meta"]["region"])
    )
    retime_plans(snap)
    return snap


def _key(stop: dict) -> str:
    """A plan stop's key in meta.planner, as planner.js keys it."""
    return "base" if stop["id"] == "base" else f"{stop.get('lens', 'dropoff')}:{stop['id']}"


def retime_plans(snap: dict) -> None:
    """In place: each plan keeps its stops, order, departure and dwell; arrivals follow meta.planner's hours,
    as the dashboard planner adds them up, and the plan ends back at the base, as patrol writes it. Then
    meta.figures' <asset>_h is export's own count of the trip. A leg with no hours fails loudly."""
    pl = snap["meta"]["planner"]
    at = {k: i for i, k in enumerate(pl["keys"])}
    for asset, stops in snap["plan"].items():
        if len(stops) < 2:  # no trip to time
            continue
        if stops[-1]["id"] != "base":
            stops.append({**stops[0]})
        t0, t = pd.Timestamp(stops[0]["arrival_utc"]), 0.0
        for prev, s in pairwise(stops):
            a, b = _key(prev), _key(s)
            h = pl["hours"][asset][at[a]][at[b]]
            if h is None:
                raise ValueError(f"{asset} plan: no {asset} hours from {a} to {b}")
            t += prev["dwell_h"] + h
            arrival = t0 + pd.Timedelta(hours=t)
            s["arrival_utc"] = arrival.strftime("%Y-%m-%dT%H:%M:%SZ")
            s["at_h"] = round((arrival.floor("s") - t0).total_seconds() / 3600, 4)
        snap["meta"].setdefault("figures", {})[f"{asset}_h"] = export._hours(stops)


def main(argv: list[str] | None = None) -> None:
    path = Path((argv if argv is not None else sys.argv[1:] or [str(SHIPPED)])[0])
    path.write_text(json.dumps(upgrade(json.loads(path.read_text())), separators=(",", ":")))


if __name__ == "__main__":
    main()

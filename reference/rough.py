"""Rough reference stages for the study area, from files that cover all of Europe (#641): `python -m reference.rough`.

Enough for the engine, not a replacement for reference.run: the coastline is Natural Earth 1:10m, about 1 km off, and
the layers nobody built (inshore grounds, lanes, ports, fixed bright spots) are empty or false. Reads from raw/:
- land-10m.json: the file of that name in the npm package world-atlas 2.0.2 (`npm pack world-atlas@2.0.2`, unpack);
- gfw_presence.parquet: GFW's AIS presence for at least the area.
"""

import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

from core import io
from core.config import load
from core.crs import to_utm
from core.grid import gfw_spots
from reference.cells import build_cells, dist_coast, regrid_presence

log = logging.getLogger(__name__)


def land(topojson: Path, view: BaseGeometry) -> BaseGeometry:
    """The land inside `view`, in degrees. Holes in land (inland seas) count as land."""
    topo = json.loads(topojson.read_text())
    scale, shift = topo["transform"]["scale"], topo["transform"]["translate"]
    arcs = [np.cumsum(a, axis=0) * scale + shift for a in topo["arcs"]]

    def ring(ids: list[int]) -> np.ndarray:  # ~i is arc i backwards; arcs share their end points
        parts = [arcs[i] if i >= 0 else arcs[~i][::-1] for i in ids]
        return np.concatenate([p[1 if k else 0 :] for k, p in enumerate(parts)])

    found = []
    for shape in topo["objects"]["land"]["geometries"]:
        for polygon in shape["arcs"]:
            whole = Polygon(ring(polygon[0]))
            if whole.intersects(view):
                found.append(shapely.make_valid(whole).intersection(view))
    if not found:
        raise ValueError(f"{topojson}: no land in or near the study area; is the box right?")
    return shapely.union_all(found)


def _utm(degrees: BaseGeometry, step: float) -> BaseGeometry:
    """Projected, with a point at least every `step` degrees so long straight edges bend as they should."""
    return shapely.transform(degrees.segmentize(step), lambda c: np.c_[to_utm(c[:, 0], c[:, 1])])


def build() -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """(reference/cells, reference/presence_2km, reference/gfw_spots) of config region_bbox. Known-answer test: test_rough.py."""
    cfg = load(io.CONFIG_PATH)[0]
    b = cfg["region_bbox"]
    lo, hi = np.array([b["lon_min"], b["lat_min"]]), np.array([b["lon_max"], b["lat_max"]])
    # a degree more land than the box, so the distance to the coast is right at its edges
    coast = _utm(land(io.raw_root() / "land-10m.json", box(*(lo - 1), *(hi + 1))), 0.02)
    cells = build_cells(_utm(box(*lo, *hi), 0.05), coast)
    flags = dict.fromkeys(["lane", "anchorage", "port_zone", "exclusion"], False)
    cells = cells.assign(
        inshore_frac=np.nan,
        static_frac=0.0,
        dist_coast_m=dist_coast(cells, coast.boundary),
        **flags,
    ).reset_index(drop=True)

    (x0, y0), (x1, y1) = lo - 0.1, hi + 0.1  # cells on the edge share GFW spots outside the box
    near = [("lon", ">", x0), ("lon", "<", x1), ("lat", ">", y0), ("lat", "<", y1)]
    presence = pd.read_parquet(io.raw_root() / "gfw_presence.parquet", filters=near)
    if presence.empty:
        raise ValueError("raw/gfw_presence.parquet has no AIS hours in the study area")
    presence = regrid_presence(presence.astype({"speed_bin": str, "vessel_type": str}))
    spots = gfw_spots(cells, coast, b, cfg["engine"]["gfw_grid_deg"])
    return cells, presence[presence["cell_id"].isin(set(cells["cell_id"]))], spots


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cells, presence, spots = build()
    io.write_stage("reference/cells", cells, "real")
    io.write_stage("reference/presence_2km", presence, "real")
    io.write_stage("reference/gfw_spots", spots, "real")
    log.info(
        "%d cells, %.0f km2 of sea, %.0f AIS hours",
        len(cells), cells["sea_frac"].sum() * 4, presence["hours"].sum(),
    )  # fmt: skip

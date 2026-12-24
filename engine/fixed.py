"""Things that never move (#581): buoys and rocks that a public source puts on the chart, and spots that only look fixed.

A listed object (config engine.fixed.objects, one row each with its position and source) is a known layer: engine.looks
counts the detections at it and engine.layers fits its rate. A spot is never explained from its detections alone,
because a boat without AIS that comes back to one place looks exactly the same. Such spots are only listed for a person
to check on a chart (engine/suspects, `python -m engine.fixed`); the model goes on treating them as unexplained.
"""

import logging

import numpy as np
import pandas as pd

from core import io
from core.config import Config, load
from core.crs import to_wgs84

log = logging.getLogger(__name__)


def _spot(lon, lat, step: float) -> pd.MultiIndex:
    """The grid spot GFW reports a position as: rounded to the nearest step. At the published places of the 15
    listed objects the nearest spot holds 27 detections without AIS, the spot by the south-west corner rule 4."""
    lon, lat = (np.round(np.asarray(v, float) / step).astype(int) for v in (lon, lat))
    return pd.MultiIndex.from_arrays([lon, lat])


def names_at(lon, lat, cfg: Config) -> np.ndarray:
    """Name of the listed object at each position, None where there is none. An object covers one grid spot, about 1 km
    across, so the rest of its 2 km cell stays unexplained. Raises on a row without a name, position or source."""
    path = io.ROOT / cfg["engine"]["fixed"]["objects"]
    rows = pd.read_csv(path)
    if rows.isna().any(axis=None) or rows["name"].duplicated().any():
        raise ValueError(f"{path}: every object needs its own name and every column filled in")
    if not (rows["lat"].between(-90, 90) & rows["lon"].between(-180, 180)).all():
        raise ValueError(f"{path}: a position is not in degrees")
    step = cfg["engine"]["gfw_grid_deg"]
    listed = rows.groupby(_spot(rows["lon"], rows["lat"], step))["name"].agg(" + ".join)
    at = listed.reindex(_spot(lon, lat, step)).to_numpy(object, copy=True)
    at[pd.isna(at)] = None
    return at


def suspects(
    sightings: pd.DataFrame, looks: pd.DataFrame, step: float, min_days: int
) -> pd.DataFrame:
    """engine/suspects rows: grid spots seen on at least min_days separate days, never with AIS, with no listed object.
    A fixed thing nobody listed, or a regular visitor: only a chart can tell. Known-answer test: test_fixed.py."""
    if sightings["matched"].isna().all():
        raise ValueError("this radar source does not say which detections match AIS")
    lon, lat = to_wgs84(sightings["x_m"].to_numpy(), sightings["y_m"].to_numpy())
    # sightings hold the reported spot plus half a step (engine.looks)
    s = sightings.assign(
        lon=np.round(np.round(lon / step - 0.5) * step, 6),
        lat=np.round(np.round(lat / step - 0.5) * step, 6),
        dark=sightings["matched"].eq(False).fillna(False).astype(bool),
    )
    out = s.groupby(["lon", "lat"], as_index=False).agg(
        cell_id=("cell_id", "first"),
        days=("date", "nunique"),
        first_date=("date", "min"),
        last_date=("date", "max"),
        dist_coast_m=("dist_coast_m", "first"),
        dark=("dark", "all"),
        listed=("object", "count"),
    )
    out = out[out["dark"] & (out["listed"] == 0) & (out["days"] >= min_days)]
    looked = looks.groupby("cell_id")["date"].nunique()
    out = out.assign(looked_days=out["cell_id"].map(looked)).drop(columns=["dark", "listed"])
    return out.sort_values("days", ascending=False, ignore_index=True)


def run() -> None:
    """Build engine/suspects from the last engine run."""
    cfg = load(io.CONFIG_PATH)[0]["engine"]
    min_days = cfg["fixed"]["suspect_min_days"]
    if min_days is None:
        raise ValueError("config engine.fixed.suspect_min_days is not decided yet")
    seen = io.read_stage("engine/sightings")
    out = suspects(seen, io.read_stage("engine/looks"), cfg["gfw_grid_deg"], min_days)
    io.write_stage("engine/suspects", out, io.read_provenance("engine/sightings"))
    log.info("%d spots to check on a chart\n%s", len(out), out.to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()

"""The sighting record (engine/sightings, #604): one row per detection counted in engine/looks, with what the sensor
saw, where and when that was, and what the model expected there. Behaviour cards (#605) are built on it.

A field without a source is empty, never guessed. Depth, slipway, wind and tide have no source yet and no column.
"""

import numpy as np
import pandas as pd

from core import io
from core.crs import to_wgs84
from engine import sky

_DAY = ["cell_id", "date"]
_FLAGS = ["lane", "anchorage", "port_zone", "exclusion"]
_CELL = ["dist_coast_m", "sea_frac", "inshore_frac", "static_frac", *_FLAGS]


def build(
    dets: pd.DataFrame, looks: pd.DataFrame, regions: pd.Series, mu: pd.DataFrame
) -> pd.DataFrame:
    """engine/sightings rows. dets and looks: looks.with_detections. regions: region_id per cell_id. mu:
    layers.expected, one row per look. Raises unless the rows add up to every look's y.
    Known-answer test: test_sightings.py.
    """
    y = looks.set_index(_DAY)["y"]
    rebuilt = dets.groupby(_DAY)["weight"].sum()
    if not rebuilt.index.isin(y.index).all() or not np.allclose(
        rebuilt.reindex(y.index, fill_value=0.0), y
    ):
        raise ValueError("the detections do not add up to y in engine/looks")

    cells = io.read_cells().set_index("cell_id")[_CELL].astype(dict.fromkeys(_FLAGS, "boolean"))
    for c in [*_FLAGS, "static_frac"]:
        if not cells[c].any():
            cells[c] = pd.NA if c in _FLAGS else np.nan  # nowhere at all: that layer was not built
    out = dets.merge(looks[_DAY].join(mu), on=_DAY).join(cells, on="cell_id")
    lon, lat = to_wgs84(out["x_m"].to_numpy(), out["y_m"].to_numpy())
    # GFW gives only the hour, and Sentinel-1 passes near dawn and dusk: say up or down if the whole hour agrees
    hour = out["time_utc"].dt.floor("h")
    start, end = (
        sky.sun_altitude(t, lon, lat) > sky.HORIZON_DEG
        for t in (hour, hour + pd.Timedelta(hours=1))
    )
    return out.assign(
        region_id=out["cell_id"].map(regions),
        matched=out["matched"].astype("boolean"),
        sun_up=pd.Series(start, out.index, dtype="boolean").mask(start != end),
        moon_phase=sky.moon_phase(out["time_utc"]),
    )

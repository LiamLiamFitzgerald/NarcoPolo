"""Static map of normal at sea: cells and layers, masks, piers and travel times (docs/specs/P3.md)."""

from core import io

_STAGES = (
    "reference/cells",
    "reference/land",
    "reference/piers",
    "reference/travel_hours",
    "reference/presence_2km",
)


def run() -> None:
    """make all. Simulator (or ingest stubs): `make sim` already wrote the reference files; check them and stop.
    Real raw/: build cells, land, piers, travel times, the 2 km presence (#208) and the rasters from raw/ and write
    them through core.io."""
    if not io.raw_is_real():
        for name in _STAGES:
            io.read_stage(name)
        return
    from reference import _real

    r = _real.build()
    io.write_stage("reference/cells", r.cells, "real")
    io.write_stage("reference/land", r.land, "real")
    io.write_stage("reference/piers", r.piers, "real")
    io.write_stage("reference/travel_hours", r.travel, "real")
    io.write_stage("reference/presence_2km", r.presence, "real")
    io.write_stage("reference/gfw_spots", r.gfw_spots, "real")
    for name, (array, pixel_m) in r.rasters.items():
        _real.write_raster(name, array, pixel_m)

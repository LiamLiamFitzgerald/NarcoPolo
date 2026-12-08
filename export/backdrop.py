"""What the map is drawn on (#446): the basemap GeoJSON (study area, land, closed areas) and the
Sentinel-1 radar backdrop image."""

import base64
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import transform, unary_union
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from core import io
from core.crs import to_wgs84


def basemap(coastline: BaseGeometry) -> dict:
    """GeoJSON in WGS 84. simplify(50) is in metres, so it runs before the conversion."""
    geom = transform(
        coastline.simplify(50),
        lambda xy: np.column_stack(to_wgs84(xy[:, 0], xy[:, 1])),
    )
    return {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {}, "geometry": mapping(geom)}],
    }


def _basemap(
    study_area: BaseGeometry, land: BaseGeometry | None, areas: pd.DataFrame | None = None
) -> dict:
    """The study-area outline, and the land (#133) when reference/land exists: on real data that is the
    real coast of Ireland from the OSM coastline; the simulator writes a straight one. Closed and
    protected areas (#322) are added when reference/closed_areas exists."""
    fc = basemap(study_area)
    fc["features"][0]["properties"] = {"kind": "study_area"}
    if land is not None:
        fc["features"].append({**basemap(land)["features"][0], "properties": {"kind": "land"}})
    if areas is not None:
        fc["features"] += _closed_area_features(areas)
    return fc


def _read_land() -> BaseGeometry | None:
    """reference/land, an optional layer (#133): None when P3 has not written it. A stale or broken layer
    fails loudly (#442), never reads as "no land"."""
    if not io.has_stage("reference/land"):
        return None
    return unary_union(list(io.read_stage("reference/land").geometry))


def _closed_area_features(areas: pd.DataFrame) -> list[dict]:
    """reference/closed_areas (#322) as basemap features in WGS 84, kind "closed_area"."""
    return [
        {
            **basemap(r["geometry"])["features"][0],
            "properties": {"kind": "closed_area", "name": str(r["name"]), "type": str(r["type"])},
        }
        for r in areas.to_dict("records")
    ]


_PNG = b"\x89PNG\r\n\x1a\n"
_BACKDROP_MAX = 1_000_000  # bytes (contract #263); the snapshot must stay under 5 MB


def _backdrop(png: bytes, meta: dict) -> dict:
    """The Sentinel-1 radar backdrop as a data URI the dashboard can draw offline."""
    if not png.startswith(_PNG):
        raise ValueError("radar backdrop is not a PNG")
    if len(png) > _BACKDROP_MAX:
        raise ValueError("radar backdrop is over 1 MB")
    if len(meta.get("bounds", [])) != 4:
        raise ValueError("radar backdrop needs bounds [lon_min, lat_min, lon_max, lat_max]")
    return {
        "image": "data:image/png;base64," + base64.b64encode(png).decode(),
        "bounds": [float(v) for v in meta["bounds"]],
        "attribution": str(meta.get("attribution", "Contains modified Copernicus Sentinel data")),
        # how the passes were combined, for the legend: P3's file is a median (#263), raw/s1 the latest pass (#387)
        "method": str(meta.get("method", "median")),
        "from": meta.get("from"),
        "to": meta.get("to"),
    }


def _read_backdrop(t: date | None = None) -> dict | None:
    """reference/radar_backdrop.png and .json if P3 has written them (contract #263); else the composite of
    the Sentinel-1 scenes in raw/s1 up to T (#387); else None.
    shortcut: reads P3's files directly; switch to the core.io reader once P1 adds it in #263."""
    ref = io.stage_path("reference/cells").parent
    png, meta = ref / "radar_backdrop.png", ref / "radar_backdrop.json"
    if png.exists() and meta.exists():
        return _backdrop(png.read_bytes(), json.loads(meta.read_text()))
    made = _raw_backdrop(io.raw_root(), t) if t is not None else None
    return _backdrop(*made) if made else None


# Display settings for the raw/s1 composite (#387): how it looks, not a statistic. TODO(P7) #387: confirm.
_BACKDROP_WIDTH_PX = 1600  # widest image; halved until the PNG fits _BACKDROP_MAX
_STRETCH_PCT = (
    2,
    98,
)  # grey runs from these percentiles of the shown VV values (dB), clipped beyond


def _scenes(root: Path, t: date) -> list[tuple[pd.Timestamp, Path]]:
    """raw/s1/<id>.tif with their start times, up to T (never a scene after the snapshot date), oldest first."""
    out = []
    for meta in sorted((root / "s1").glob("*.json")):
        when = pd.Timestamp(json.loads(meta.read_text())["start_time"])
        if when.date() <= t and meta.with_suffix(".tif").exists():
            out.append((when, meta.with_suffix(".tif")))
    return sorted(out, key=lambda x: x[0])


def _attribution(root: Path, scenes: list[tuple[pd.Timestamp, Path]]) -> str:
    """From raw/manifest.json: simulated scenes say so; real ones carry the Copernicus credit."""
    files = (
        json.loads((root / "manifest.json").read_text()).get("files", {})
        if (root / "manifest.json").exists()
        else {}
    )
    sim = [
        files.get(f"s1/{p.name}", {}).get("request", {}).get("simulated") is True for _, p in scenes
    ]
    if all(sim):
        return "Simulated radar image from the simulator: not real satellite data"
    return f"Contains modified Copernicus Sentinel data {scenes[-1][0].year}"


def _raw_backdrop(root: Path, t: date) -> tuple[bytes, dict] | None:
    """The VV band of every scene up to T, reprojected to WGS 84 over the scenes' joint footprint; the latest
    scene wins per pixel. Pixels no scene covered are transparent, never black (Design principle 4).
    Grey PNG with an alpha band, at most _BACKDROP_WIDTH_PX wide and under _BACKDROP_MAX bytes."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject, transform_bounds

    scenes = _scenes(root, t)
    if not scenes:
        return None
    srcs = [rasterio.open(p) for _, p in scenes]
    try:
        crs = srcs[0].crs
        if any(s.crs != crs for s in srcs):
            raise ValueError("raw/s1 scenes are not all on one grid CRS")
        b = [s.bounds for s in srcs]
        utm = (
            min(x.left for x in b),
            min(x.bottom for x in b),
            max(x.right for x in b),
            max(x.top for x in b),
        )
        lon0, lat0, lon1, lat1 = transform_bounds(crs, "EPSG:4326", *utm)
        width = min(_BACKDROP_WIDTH_PX, round((utm[2] - utm[0]) / srcs[0].res[0]))
        while True:
            height = max(1, round(width * (utm[3] - utm[1]) / (utm[2] - utm[0])))
            dst = from_bounds(lon0, lat0, lon1, lat1, width, height)
            vv = np.full((height, width), np.nan, np.float32)
            for s in srcs:  # oldest first, so a later scene overwrites
                tmp = np.full_like(vv, np.nan)
                reproject(
                    s.read(1).astype(np.float32), tmp, src_transform=s.transform, src_crs=crs,
                    src_nodata=s.nodata, dst_transform=dst, dst_crs="EPSG:4326", dst_nodata=np.nan,
                    resampling=Resampling.average,
                )  # fmt: skip
                vv = np.where(np.isfinite(tmp), tmp, vv)
            seen = np.isfinite(vv)
            lo, hi = np.percentile(vv[seen], _STRETCH_PCT)
            grey = np.clip((np.nan_to_num(vv, nan=lo) - lo) / max(hi - lo, 1e-9) * 255, 0, 255)
            with MemoryFile() as mem:
                with mem.open(
                    driver="PNG", width=width, height=height, count=2, dtype="uint8",
                    transform=dst, crs="EPSG:4326",
                ) as out:  # fmt: skip
                    out.write(np.stack([grey.astype(np.uint8), seen.astype(np.uint8) * 255]))
                png = mem.read()
            if len(png) <= _BACKDROP_MAX or width <= 64:
                break
            width //= 2
    finally:
        for s in srcs:
            s.close()
    meta = {
        "bounds": [lon0, lat0, lon1, lat1],
        "attribution": _attribution(root, scenes),
        "method": "latest",
        "from": scenes[0][0].date().isoformat(),
        "to": scenes[-1][0].date().isoformat(),
    }
    return png, meta

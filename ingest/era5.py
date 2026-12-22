"""ERA5 hourly single levels from the Climate Data Store (cdsapi): 10 m wind u, v and significant wave height.

cdsapi reads the key itself from ~/.cdsapirc or CDSAPI_URL / CDSAPI_KEY; this module never touches it.
One CDS request per calendar month (exact days only), merged into raw/era5.nc in the simulator's layout:
u10, v10, swh on (time, latitude, longitude), time in hours since 1900-01-01 UTC. Wind values are untouched.
Waves come on their native 0.5° grid (no CDS interpolation: jobs with `grid` never started, #406); each wind
point takes swh from the nearest wave point(s), the mean of the non-missing ones on a tie, NaN if all missing.
"""

import tempfile
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np

from core import io
from core.config import load, section
from core.io import raw_root
from ingest.cache import cached, record

# CDS catalogue id of "ERA5 hourly data on single levels"
_DATASET = section(load(io.CONFIG_PATH)[0], "ingest")["era5_dataset"]
_VARIABLES = (
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "significant_height_of_combined_wind_waves_and_swell",
)
_SHORT = ("u10", "v10", "swh")  # the netCDF names CDS gives those three
_EPOCH = "hours since 1900-01-01 00:00:00.0"
# TODO(P2): confirm the exact licence name on the CDS dataset page (question issue #216)
_LICENCE = (
    "Copernicus Climate Change Service (C3S) Climate Data Store, ERA5 hourly data on single levels; "
    "terms as accepted on the CDS dataset page. Attribution: Generated using Copernicus Climate Change "
    "Service information; neither the European Commission nor ECMWF is responsible for any use."
)

Bbox = tuple[float, float, float, float]  # lon_min, lat_min, lon_max, lat_max (WGS84)


def _client() -> Any:
    import cdsapi  # pyright: ignore[reportMissingImports]  # not in pyproject yet (issue #215)

    return cdsapi.Client(quiet=True, progress=False)


def _cds_requests(bbox: Bbox, start: date, end: date) -> list[dict]:
    """One request per calendar month listing only the window's days, so nothing outside it is fetched."""
    lon_min, lat_min, lon_max, lat_max = (float(v) for v in bbox)
    months: dict[tuple[int, int], list[date]] = {}
    for i in range((end - start).days + 1):
        d = start + timedelta(days=i)
        months.setdefault((d.year, d.month), []).append(d)
    return [
        {
            "product_type": ["reanalysis"],
            "variable": list(_VARIABLES),
            "year": [f"{y}"],
            "month": [f"{m:02d}"],
            "day": [f"{d.day:02d}" for d in days],
            "time": [f"{h:02d}:00" for h in range(24)],  # UTC
            "area": [lat_max, lon_min, lat_min, lon_max],  # N, W, S, E
            "data_format": "netcdf",
            "download_format": "unarchived",
        }
        for (y, m), days in months.items()
    ]


def _netcdfs(download: Path) -> list[Path]:
    """CDS may zip one file per stream (wind and waves); unpack if so."""
    if not zipfile.is_zipfile(download):
        return [download]
    out = download.with_suffix(".d")
    with zipfile.ZipFile(download) as z:
        names = [n for n in z.namelist() if n.endswith(".nc")]
        z.extractall(out, members=names)
    return [out / n for n in names]


def _read(path: Path) -> dict[str, Any]:
    with netCDF4.Dataset(path) as nc:
        tname = "valid_time" if "valid_time" in nc.variables else "time"
        t = nc.variables[tname]
        when = netCDF4.num2date(t[:], t.units, getattr(t, "calendar", "standard"))
        part = {
            "time": np.asarray(netCDF4.date2num(when, _EPOCH), dtype=np.int64),
            "latitude": np.asarray(nc.variables["latitude"][:], dtype=np.float32),
            "longitude": np.asarray(nc.variables["longitude"][:], dtype=np.float32),
            "vars": {},
        }
        for name in _SHORT:
            if name in nc.variables:
                v = nc.variables[name]
                data = np.ma.filled(np.ma.asarray(v[:], dtype=np.float32), np.nan)  # missing -> NaN
                part["vars"][name] = (data, v.units)
    return part


def _nearest(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """(len(dst), len(src)) 0/1 weights: the source coordinates nearest each target one, ties all kept."""
    d = np.abs(dst.astype(np.float64)[:, None] - src.astype(np.float64)[None, :])
    return (d <= d.min(axis=1, keepdims=True) + 1e-6).astype(np.float64)


def _to_grid(
    data: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray, lat: np.ndarray, lon: np.ndarray
) -> np.ndarray:
    """(time, src_lat, src_lon) -> (time, lat, lon): mean of the non-missing nearest source points; NaN if none."""
    wy, wx = _nearest(src_lat, lat), _nearest(src_lon, lon)
    ok = ~np.isnan(data)
    total = np.einsum(
        "ia,tab,jb->tij", wy, np.where(ok, data, 0.0), wx
    )  # missing points add nothing
    count = np.einsum("ia,tab,jb->tij", wy, ok.astype(np.float64), wx)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan).astype(np.float32)


def _write(path: Path, parts: list[dict[str, Any]]) -> None:
    wind = [p for p in parts if "u10" in p["vars"]]
    if not wind:
        raise ValueError("CDS returned no ['u10']")
    lat, lon = wind[0]["latitude"], wind[0]["longitude"]
    chunks: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {n: [] for n in _SHORT}
    units: dict[str, str] = {}
    for p in parts:
        same = np.array_equal(p["latitude"], lat) and np.array_equal(p["longitude"], lon)
        if not same and set(p["vars"]) - {"swh"}:
            raise ValueError(
                "ERA5 wind parts come on different grids; only waves are put on the wind grid"
            )
        for name, (data, unit) in p["vars"].items():
            if not same:
                data = _to_grid(data, p["latitude"], p["longitude"], lat, lon)
            chunks[name].append((p["time"], data))
            units[name] = unit
    if missing := [n for n in _SHORT if not chunks[n]]:
        raise ValueError(f"CDS returned no {missing}")
    time, merged = None, {}
    for name in _SHORT:
        t = np.concatenate([c[0] for c in chunks[name]])
        order = np.argsort(t, kind="stable")
        if time is None:
            time = t[order]
        elif not np.array_equal(time, t[order]):
            raise ValueError(f"{name} has a different time axis from {_SHORT[0]}")
        merged[name] = np.concatenate([c[1] for c in chunks[name]])[order]
    assert time is not None
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as nc:
        nc.title = f"ERA5 hourly single levels ({_DATASET}), Copernicus Climate Data Store"
        for name, data, unit, dtype in (
            ("time", time, _EPOCH, np.int32),
            ("latitude", lat, "degrees_north", np.float32),
            ("longitude", lon, "degrees_east", np.float32),
        ):
            nc.createDimension(name, len(data))
            var = nc.createVariable(name, dtype, (name,))
            var.units = unit
            var[:] = data.astype(dtype)
        for name in _SHORT:
            var = nc.createVariable(
                name, np.float32, ("time", "latitude", "longitude"), fill_value=np.float32(np.nan)
            )
            var.units = units[name]
            var[:] = merged[name]


def fetch_era5(bbox: Bbox, start: date, end: date) -> Path:
    """raw/era5.nc for [start, end] (UTC days, end included) over bbox; a cached request downloads nothing."""
    requests = _cds_requests(bbox, start, end)
    req = {"source": "era5", "dataset": _DATASET, "requests": requests}
    if (hit := cached(req)) is not None:
        return hit
    path = raw_root() / "era5.nc"
    path.parent.mkdir(parents=True, exist_ok=True)
    client = _client()
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        parts = []
        for i, cds_request in enumerate(requests):
            target = Path(tmp) / f"part{i}.download"
            client.retrieve(_DATASET, cds_request, str(target))
            parts += [_read(p) for p in _netcdfs(target)]
        _write(path, parts)
    record(req, path, _LICENCE)
    return path

#!/usr/bin/env python3
"""make real-smoke: run `make all` on simulator data rewritten into the file layout P2's real fetchers write,
to find the crashes real data will hit before it arrives.

1. `python -m sim` into a scratch NARCO_RAW / NARCO_DATA / NARCO_REPORTS (never the checkout's folders, #331).
2. Rewrite raw/ through P2's own writers with fake network clients:
   - era5.nc: ingest.era5.fetch_era5 fed by ingest's FakeCDS (CDS netCDF4 layout, valid_time in seconds).
   - gfw_sar / gfw_presence: ingest.gfw._write with P2's schemas; SAR gridded the way the 4Wings report is
     (scene_id null, length_m NaN, gridded True, 0.01 degree cell, whole hour); presence with config `gfw` labels.
   - s1: ingest.s1.fetch_scene with a fake openEO connection, so the .tif comes from _to_db100 (nodata -32768
     outside the swath, on the whole chip) and the .json from P2's code (request-hash name, pass_id only in
     the .json, WGS84 footprint, no prf/slant/incidence/satellite_speed_ms keys, heading_deg null on every 3rd
     pass); s1_passes.json from select_passes.
   The manifest holds no "simulated" entry, so reference/coverage take their real path and sim refuses to
   overwrite the folder (#331); the copied static layers are marked {"real_smoke": True}.
3. Run every scripts.run_all step, catch the first exception per step, print step -> ok / error.

Scene chips stay the simulator's chip window, not the whole region extent fetch_scene asks openEO for.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shapely

from core import io
from core.crs import to_wgs84
from scripts.run_all import STEPS

_SPEED_BIN = {"0-2": "<2", "8+": "10-15"}  # sim label -> a label config gfw.speed_bins offers
_VESSEL = {
    "cargo": "cargo",
    "tanker": "carrier",
}  # sim type -> a type config gfw.vessel_types offers
_STATIC = {
    "real_smoke": True
}  # request of a copied static layer: not "simulated", so sim refuses it


def _where(exc: BaseException) -> str:
    """Innermost frame inside the repo, as file:line."""
    frames = [
        f
        for f in traceback.extract_tb(exc.__traceback__)
        if f.filename.startswith(str(io.ROOT)) and "/.venv/" not in f.filename
    ]
    f = frames[-1] if frames else traceback.extract_tb(exc.__traceback__)[-1]
    return f"{Path(f.filename).relative_to(io.ROOT) if frames else f.filename}:{f.lineno}"


def _step(name: str, fn: Any, table: list) -> None:
    print(f"== {name}", flush=True)
    try:
        fn()
        table.append((name, "ok", ""))
    except Exception as e:  # noqa: BLE001  # the point is to collect them
        traceback.print_exc()
        table.append(
            (name, "error", f"{type(e).__name__}: {' '.join(str(e).split())[:400]} ({_where(e)})")
        )


def _era5(raw: Path, keep: Path) -> None:
    import netCDF4

    from ingest import _stub, era5
    from ingest.tests.conftest import FakeCDS

    shutil.move(raw / "era5.nc", keep / "era5_sim.nc")
    with netCDF4.Dataset(keep / "era5_sim.nc") as nc:
        t = netCDF4.num2date(nc["time"][:], nc["time"].units)
    days = [date(d.year, d.month, d.day) for d in (t[0], t[-1])]
    era5._client = lambda: FakeCDS(keep / "era5_sim.nc")  # pyright: ignore[reportAttributeAccessIssue]
    era5.fetch_era5(_stub.region(), days[0], days[1])


def _gfw(raw: Path) -> None:
    from ingest import _stub, gfw

    s, bbox = gfw._settings(), _stub.region()
    sar = pd.read_parquet(raw / "gfw_sar.parquet")
    pres = pd.read_parquet(raw / "gfw_presence.parquet")
    win = lambda d: gfw._window(bbox, min(d), max(d))
    sar_out = pd.DataFrame(
        {
            "scene_id": None,
            "timestamp": pd.to_datetime(sar["timestamp"], utc=True).dt.floor("h"),
            "lon": (sar["lon"] / 0.01).round() * 0.01,  # the report's HIGH cell
            "lat": (sar["lat"] / 0.01).round() * 0.01,
            "matched": sar["matched"],
            "length_m": float("nan"),
            "gridded": True,
        }
    )
    d = pd.to_datetime(sar["timestamp"]).dt.date
    req = {
        "source": "gfw_sar",
        **win(d),
        "matched": dict(s["sar_matched"]),
        "chunk": s["chunk_days"],
    }
    gfw._write(req, "gfw_sar.parquet", sar_out, gfw._SAR)
    pres_out = pres.assign(
        speed_bin=pres["speed_bin"].map(_SPEED_BIN), vessel_type=pres["vessel_type"].map(_VESSEL)
    )
    pres_out = pres_out.groupby(["lon", "lat", "date", "speed_bin", "vessel_type"], as_index=False)[
        "hours"
    ].sum()
    pres_out["date"] = pd.to_datetime(pres_out["date"]).dt.date
    req = {
        "source": "gfw_presence", **win(pres_out["date"]),
        "vessel_types": dict(s["vessel_types"]), "speed_bins": dict(s["speed_bins"]),
        "join": s["filter_join"], "chunk": s["chunk_days"],
    }  # fmt: skip
    gfw._write(req, "gfw_presence.parquet", pres_out[list(gfw._PRESENCE.names)], gfw._PRESENCE)


class _FakeOpenEO:
    """openEO connection stand-in: execute_batch writes linear sigma0 (float32, NaN outside the swath) on the
    chip window that every simulator scene shares."""

    def __init__(self, scenes: dict[str, tuple[np.ndarray, Any]], grid: tuple[Any, int, int]):
        self.scenes, self.grid, self.pass_id = scenes, grid, ""

    def load_collection(self, *a: Any, **kw: Any) -> "_FakeOpenEO":
        return self

    def sar_backscatter(self, **kw: Any) -> "_FakeOpenEO":
        return self

    def resample_spatial(self, **kw: Any) -> "_FakeOpenEO":
        return self

    def execute_batch(self, outputfile: Path, title: str, **kw: Any) -> None:
        import rasterio

        db, col = self.scenes[title.removeprefix("s1 ")]
        transform, h, w = self.grid
        lin = np.full((2, h, w), np.nan, np.float32)
        lin[:, :, col : col + db.shape[2]] = 10 ** (db.astype(np.float64) / 1000)
        profile = {"driver": "GTiff", "width": w, "height": h, "count": 2, "dtype": "float32",
                   "crs": "EPSG:32629", "transform": transform}  # fmt: skip
        with rasterio.open(outputfile, "w", **profile) as dst:
            dst.write(lin)


def _s1(raw: Path) -> None:
    import rasterio
    from rasterio.transform import from_origin

    from ingest import s1

    tifs = sorted((raw / "s1").glob("*.tif"))
    metas, arrays = [], {}
    for tif in tifs:
        with rasterio.open(tif) as r:
            arrays[tif] = (r.read(), r.transform.c, r.transform.f, r.height)
        metas.append(json.loads(tif.with_suffix(".json").read_text()))
    xmin = min(a[1] for a in arrays.values())
    xmax = max(a[1] + a[0].shape[2] * s1._PX for a in arrays.values())
    ytop, h = arrays[tifs[0]][2], arrays[tifs[0]][3]
    grid = (from_origin(xmin, ytop, s1._PX, s1._PX), h, round((xmax - xmin) / s1._PX))
    scenes = {
        m["pass_id"]: (a[0], round((a[1] - xmin) / s1._PX))
        for m, a in zip(metas, arrays.values(), strict=True)
    }
    s1._conn = _FakeOpenEO(scenes, grid)
    for tif in tifs:
        tif.unlink()
        tif.with_suffix(".json").unlink()
    rows = []
    for i, m in enumerate(sorted(metas, key=lambda m: m["start_time"])):
        fp = shapely.from_wkt(m["footprint"])
        if m.get("footprint_crs") == "EPSG:32629":
            fp = shapely.transform(fp, lambda xy: np.column_stack(to_wgs84(xy[:, 0], xy[:, 1])))
        t = pd.Timestamp(m["start_time"]).tz_convert("UTC")
        rows.append({
            "pass_id": m["pass_id"], "time": t, "end_time": t, "orbit_dir": m["orbit_direction"],
            "rel_orbit": int(m["relative_orbit"]), "footprint": fp.wkt,
            "heading_deg": np.nan if i % 3 == 0 else m["heading_deg"],  # a one-slice pass: unknown
        })  # fmt: skip
    passes = pd.DataFrame(rows)
    for r in passes.to_dict("records"):
        s1.fetch_scene(r)
    s1.select_passes(passes, raw / "era5.nc")


def rewrite(raw: Path, keep: Path, table: list) -> None:
    """Rewrite the simulator's raw/ into P2's real layout, source by source; a failing source is skipped."""
    from ingest import cache

    old = json.loads((raw / "manifest.json").read_text())
    (raw / "manifest.json").write_text(json.dumps({"latest": old["latest"], "files": {}}))
    _step("ingest: era5", lambda: _era5(raw, keep), table)
    _step("ingest: gfw", lambda: _gfw(raw), table)
    _step("ingest: s1", lambda: _s1(raw), table)
    done = json.loads((raw / "manifest.json").read_text())["files"]
    for rel, entry in old["files"].items():
        if rel not in done and (raw / rel).is_file():
            cache.record(_STATIC | {"file": rel}, raw / rel, entry["licence"])


def _sim_region() -> None:
    """The simulator's coastline only crosses its own box, not config region_bbox: build reference on that box,
    as reference/tests/test_real.py does."""
    import geopandas as gpd
    from shapely.geometry import box

    from core.grid import FINE
    from reference import _real

    fine = io.read_stage("reference/cells").query("level == 2000")
    x0, y0, x1, y1 = gpd.GeoSeries(fine.geometry).total_bounds
    _real.region = lambda: box(x0, y0, x1, y1 + FINE)  # pyright: ignore[reportAttributeAccessIssue]


def _stand_ins() -> None:
    """--stand-in: the fixes suggested in the module issues this script opened, patched in memory only, so the
    steps after a known crash get exercised too. Never written to another module's files."""
    import re

    from reference import cells

    def bin_low(label: str) -> float:  # GFW labels "<2", "2-4", ">25"
        m = re.match(r"\s*[<>]?\s*(\d+(?:\.\d+)?)", str(label))
        if m is None:
            raise ValueError(f"unreadable speed bin {label!r}")
        return 0.0 if str(label).strip().startswith("<") else float(m.group(1))

    cells._bin_low = bin_low  # pyright: ignore[reportAttributeAccessIssue]

    import math

    import patrol
    from detect import ghost, pipeline

    def heading(meta: dict) -> float:  # unknown heading: no ghost test for that pass
        try:
            return ghost.azimuth_heading(meta)
        except ValueError:
            return math.nan

    pipeline.azimuth_heading = heading  # pyright: ignore[reportAttributeAccessIssue]
    is_ghost = ghost.is_ghost
    pipeline.is_ghost = lambda c, img, h, *a, **k: (  # pyright: ignore[reportAttributeAccessIssue]
        False if math.isnan(h) else is_ghost(c, img, h, *a, **k)
    )
    run_pass = pipeline.run_pass

    def typed_pass(*a: Any, **k: Any) -> pd.DataFrame:  # an empty pass made ghost float64
        return run_pass(*a, **k).astype({"ghost": bool})

    pipeline.run_pass = typed_pass  # pyright: ignore[reportAttributeAccessIssue]

    # base_port and start_hour_utc wait for a human map check (#103): the simulator's stand-ins
    def base(cfg: Any) -> tuple[tuple[float, float], bool]:
        piers = io.read_stage("reference/piers")
        p = piers[piers["road_access"]].sort_values("pier_id").geometry.iloc[0]
        return (float(p.x), float(p.y)), True

    def start(cfg: Any) -> tuple[pd.Timestamp, bool]:
        return pd.Timestamp(io.read_snapshot()["T"], tz="UTC") + pd.Timedelta(days=1), True

    patrol._base = base  # pyright: ignore[reportAttributeAccessIssue]
    patrol._start = start  # pyright: ignore[reportAttributeAccessIssue]


def main() -> int:
    scratch = Path(tempfile.mkdtemp(prefix="narco-real-smoke-"))
    for k in ("raw", "data", "reports"):
        os.environ[f"NARCO_{k.upper()}"] = str(scratch / k)
    print(f"== scratch {scratch}", flush=True)
    subprocess.run([sys.executable, "-m", "sim"], check=True, cwd=io.ROOT)
    table: list = []
    rewrite(scratch / "raw", scratch, table)
    import importlib

    _sim_region()
    if "--stand-in" in sys.argv:
        _stand_ins()

    decisions = io.ROOT / "DECISIONS.md"  # forecast appends its baseline choice there on real data
    kept = decisions.read_text()
    try:
        for name in STEPS:
            _step(name, lambda name=name: importlib.import_module(name).run(), table)
    finally:
        decisions.write_text(kept)
    print("\nstage                 result  detail")
    for name, res, detail in table:
        print(f"{name:<21} {res:<7} {detail}")
    return int(any(r == "error" for _, r, _ in table))


if __name__ == "__main__":
    raise SystemExit(main())

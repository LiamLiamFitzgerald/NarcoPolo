"""Stage files: validated on every read and write, and stamped with the config keys (A10) and the raw/ files (#599) they
were built from."""

import fnmatch
import hashlib
import json
import logging
import os
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyogrio

from core.config import Config, latest_dates, load, snapshot_date
from core.crs import EPSG
from core.schemas import JSON_CHECKS, SCHEMAS, check, check_json

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
_GPKG = {
    "reference/cells": "cells",
    "reference/piers": "piers",
    "reference/land": "land",
    "reference/closed_areas": "closed_areas",  # #322
}  # layers of reference/layers.gpkg
_STAMP = b"narco"


def data_root() -> Path:
    """data/ (or $NARCO_DATA): where every stage file lives."""
    return Path(os.environ.get("NARCO_DATA", ROOT / "data"))


def stage_path(name: str) -> Path:
    if name not in SCHEMAS:
        raise KeyError(f"unknown stage file {name!r}")
    return data_root() / ("reference/layers.gpkg" if name in _GPKG else f"{name}.parquet")


RASTERS = ("reference/sea_250m", "reference/land_mask_10m", "reference/static_mask_10m")


def raster_path(name: str) -> Path:
    """Where P3 writes and P4/P7 read the reference rasters (#85); check them with core.schemas.check_raster."""
    if name not in RASTERS:
        raise KeyError(f"unknown raster {name!r}")
    return data_root() / f"{name}.tif"


def raw_root() -> Path:
    """raw/ (or $NARCO_RAW): the shape of what P2 downloads, which the simulator imitates."""
    return Path(os.environ.get("NARCO_RAW", ROOT / "raw"))


def raw_is_real() -> bool:
    """True when raw/manifest.json lists files and none is a simulator copy ("simulated") or an ingest stub ("stub").
    Without a manifest there is nothing real to build from."""
    path = raw_root() / "manifest.json"
    if not path.exists():
        return False
    files = json.loads(path.read_text()).get("files", {})
    fake = any(
        f.get("request", {}).get("simulated") or f.get("request", {}).get("stub")
        for f in files.values()
    )
    return bool(files) and not fake


def truth_path() -> Path:
    """sim/truth.parquet under the data root; only validate reads it."""
    return data_root() / "sim" / "truth.parquet"


_KNOWN: dict[tuple[str, int], frozenset[str]] = {}


def _known_cells() -> frozenset[str]:
    """cell_ids in reference/layers.gpkg, cached until the file changes."""
    path = stage_path("reference/cells")
    if not path.exists():
        raise FileNotFoundError(
            "reference/cells must be written before any file that has a cell_id"
        )
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _KNOWN:
        ids = pyogrio.read_dataframe(
            path, layer=_GPKG["reference/cells"], columns=["cell_id"], read_geometry=False
        )
        _KNOWN.clear()
        _KNOWN[key] = frozenset(ids["cell_id"])
    return _KNOWN[key]


def _check_cells_exist(name: str, frame: pd.DataFrame) -> None:
    """Invariant: every cell_id exists in reference/layers.gpkg (the cells layer itself is the reference)."""
    if name == "reference/cells" or "cell_id" not in frame.columns:
        return
    unknown = set(frame["cell_id"]) - _known_cells()
    if unknown:
        raise ValueError(
            f"{name}: {len(unknown)} cell_id(s) not in reference/cells, e.g. {sorted(unknown)[:3]}"
        )


def write_snapshot(manifest: Mapping[str, Any]) -> Path:
    """data/snapshot.json: T and each feed's latest date, so modules that may not read raw/ (P5) still know them (A11).
    Written by ingest.fetch_all after it updates the manifest, and by the simulator."""
    dates = latest_dates(manifest)
    path = data_root() / "snapshot.json"
    path.write_text(
        json.dumps(
            {
                "T": snapshot_date(manifest).isoformat(),
                **{k: v.isoformat() for k, v in dates.items()},
            },
            indent=1,
        )
    )
    return path


def read_snapshot() -> dict[str, date]:
    """Keys: T, radar, gfw_presence, gfw_sar, era5."""
    raw = json.loads((data_root() / "snapshot.json").read_text())
    return {k: date.fromisoformat(v) for k, v in raw.items()}


def _plain(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, tuple | list):
        return [_plain(v) for v in x]
    return x


def _keys_hash(cfg: Config, keys: list[str]) -> str:
    blob = json.dumps({k: _plain(cfg[k]) for k in sorted(keys)}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _keys(cfg: Config, name: str, provenance: str) -> list[str]:
    return [
        *cfg["reads"].get(name, ["x0", "y0", "region_bbox"]),
        *(["sim"] if provenance == "simulated" else []),
    ]


_HASHED: dict[tuple[str, int, int], str] = {}


def _file_sum(path: Path, entry: Mapping[str, Any]) -> str | None:
    """SHA-256 of a raw file: the manifest's, unless the file was touched after that entry was made (edited by hand,
    or only copied) or has none; then its own, hashed once per process. None if there is neither.
    shortcut: copied Sentinel-1 scenes (150 MB each) are all hashed again in every process; have data-pull keep file
    times if that gets slow."""
    listed = entry.get("sha256")
    if not path.is_file():
        return listed
    at = path.stat()
    if listed and int(at.st_ctime) <= datetime.fromisoformat(entry["download_time"]).timestamp():
        return listed
    key = (str(path), at.st_ctime_ns, at.st_size)
    if key not in _HASHED:
        with path.open("rb") as f:
            _HASHED[key] = hashlib.file_digest(f, "sha256").hexdigest()
    return _HASHED[key]


def _raw_sum(pattern: str) -> str | None:
    """The checksum of raw/<pattern>; for a folder pattern, one over every file's name and checksum. None: no file."""
    root = raw_root()
    manifest = root / "manifest.json"
    files = json.loads(manifest.read_text()).get("files", {}) if manifest.exists() else {}
    names = {p.relative_to(root).as_posix() for p in root.glob(pattern)}
    names |= set(fnmatch.filter(files, pattern))
    sums = {n: s for n in sorted(names) if (s := _file_sum(root / n, files.get(n, {})))}
    if pattern in sums:
        return sums[pattern]
    return hashlib.sha256(json.dumps(sums).encode()).hexdigest() if sums else None


def _made_from(cfg: Config, name: str) -> dict[str, str | None] | None:
    """{raw file or folder pattern: checksum} behind a stage about to be written, through the stage files it is made
    from (config made_from). A stage file that records no checksums stands in itself, with None. None: nothing known."""
    inputs = cfg["made_from"][name]
    if isinstance(inputs, Mapping):
        inputs = inputs[cfg["engine"]["radar_source"]]
    found: dict[str, str | None] = {}
    stages = [i for i in inputs or () if i in SCHEMAS]
    for pattern in set(inputs or ()) - set(stages):
        if now := _raw_sum(pattern):
            found[pattern] = now
    for stage in filter(has_stage, stages):
        made = json.loads(_read_stamp(stage) or b"{}").get("raw")
        for pattern, then in ({stage: None} if made is None else made).items():
            if pattern not in found or then != _raw_sum(pattern):  # never hide an outdated input
                found[pattern] = then
    return found if found or inputs == () else None


def _stamp(cfg: Config, name: str, provenance: str) -> dict[str, Any]:
    return {
        # simulated data is named by its seed and config: it comes from no download
        **({"raw": _made_from(cfg, name)} if provenance == "real" else {}),
        "provenance": provenance,
        "seed": cfg["seed"] if provenance == "simulated" else "real",
        "config_hash": _keys_hash(cfg, _keys(cfg, name, provenance)),
    }


def _sidecar(
    name: str,
) -> Path:  # a GeoPackage has no file-level metadata we control, so its layers get a stamp file
    return stage_path(name).with_name(f"layers.{_GPKG[name]}.stamp.json")


def _stale(cfg: Config, name: str, stamp: dict[str, Any]) -> None:
    if _keys_hash(cfg, _keys(cfg, name, stamp["provenance"])) != stamp["config_hash"]:
        raise ValueError(
            f"{name} is stale: the config keys it reads changed since it was written; rerun its stage"
        )
    if stamp["provenance"] != "real":
        return
    made = stamp.get("raw")
    now = {pattern: _raw_sum(pattern) for pattern in made or {}}
    if changed := sorted(
        p for p, then in (made or {}).items() if then and now[p] not in (None, then)
    ):
        raise ValueError(
            f"{name} is out of date: raw/{', raw/'.join(changed)} changed since it was made; rerun its stage"
        )
    if made is None or None in now.values():
        unknown = ", ".join(sorted(p for p in now if now[p] is None)) or "its raw files"
        log.warning(
            "cannot tell whether %s is out of date: no checksum to compare for %s", name, unknown
        )


def _typed_empty(name: str, table: pa.Table) -> pa.Table:
    """A 0-row frame gives Arrow type `null` to untyped columns; give them the type a non-empty file has (#171):
    list<string> for the list-of-str columns, list<double> for the list-of-number ones, string for the rest."""
    kinds = {
        "not a list of str": pa.list_(pa.string()),
        "not a list of numbers": pa.list_(pa.float64()),
    }
    lists = {
        c: kinds[ch.error]
        for c, col in SCHEMAS[name].columns.items()
        for ch in col.checks
        if getattr(ch, "error", None) in kinds
    }
    fields = [
        f.with_type(lists.get(f.name, pa.string())) if pa.types.is_null(f.type) else f
        for f in table.schema
    ]
    return table.cast(pa.schema(fields, metadata=table.schema.metadata))


def write_stage(name: str, frame: pd.DataFrame, provenance: Literal["simulated", "real"]) -> Path:
    frame = check(name, frame)  # refuse to write a broken file
    _check_cells_exist(name, frame)
    cfg, _ = load(CONFIG_PATH)
    stamp = _stamp(cfg, name, provenance)
    path = stage_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if name in _GPKG:
        gpd.GeoDataFrame(frame, crs=EPSG).to_file(path, layer=_GPKG[name], driver="GPKG")
        _sidecar(name).write_text(json.dumps(stamp))
        return path
    if "date" in frame.columns:  # one stored type, timestamp[ns], whatever the writer passed (#171)
        frame = frame.assign(date=pd.to_datetime(frame["date"]).astype("datetime64[ns]"))
    table = _typed_empty(name, pa.Table.from_pandas(frame, preserve_index=False))
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), _STAMP: json.dumps(stamp).encode()}
    )
    pq.write_table(table, path)
    return path


def has_stage(name: str) -> bool:
    """Whether a stage file was written: the file exists, and for a layer of layers.gpkg its stamp sidecar
    too (the GeoPackage exists as soon as any one layer is written). Says nothing about staleness:
    read_stage still refuses a stale file."""
    if not stage_path(name).exists():
        return False
    return name not in _GPKG or _sidecar(name).exists()


def _read_stamp(name: str) -> bytes | None:
    if name in _GPKG:
        sidecar = _sidecar(name)
        return sidecar.read_bytes() if sidecar.exists() else None
    return (pq.read_schema(stage_path(name)).metadata or {}).get(_STAMP)


def read_provenance(name: str) -> Literal["simulated", "real"]:
    """The provenance in a stage file's core.io stamp."""
    raw = _read_stamp(name)
    if raw is None:
        raise ValueError(f"{name} carries no config stamp: it was not written by core.io")
    return json.loads(raw)["provenance"]


def read_cells() -> pd.DataFrame:
    """reference/cells without geometry."""
    return pd.DataFrame(read_stage("reference/cells").drop(columns="geometry"))


def read_stage(name: str) -> pd.DataFrame:
    if name in _GPKG:
        sidecar = _sidecar(name)
        raw = sidecar.read_bytes() if sidecar.exists() else None
        read = lambda: gpd.read_file(stage_path(name), layer=_GPKG[name])
    else:
        table = pq.read_table(stage_path(name))
        raw = (table.schema.metadata or {}).get(_STAMP)
        read = table.to_pandas
    if raw is None:
        raise ValueError(f"{name} carries no config stamp: it was not written by core.io")
    stamp = json.loads(raw)
    _stale(load(CONFIG_PATH)[0], name, stamp)
    frame = check(name, read())
    _check_cells_exist(name, frame)
    if (
        "date" in frame.columns
    ):  # one type for every reader: midnight timestamps, whatever the writer used
        frame["date"] = pd.to_datetime(frame["date"])
    return frame


def json_path(name: str) -> Path:
    if name not in JSON_CHECKS:
        raise KeyError(f"unknown JSON stage file {name!r}")
    return data_root() / f"{name}.json"


def write_json_stage(
    name: str, obj: dict[str, Any], provenance: Literal["simulated", "real"]
) -> Path:
    """patrol/plan and export/snapshot: checked, then written with a sidecar stamp so the file itself keeps its shape."""
    check_json(name, obj)
    cfg, _ = load(CONFIG_PATH)
    path = json_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, allow_nan=False))
    path.with_suffix(".stamp.json").write_text(json.dumps(_stamp(cfg, name, provenance)))
    return path


def read_json_stage(name: str) -> dict[str, Any]:
    path = json_path(name)
    sidecar = path.with_suffix(".stamp.json")
    if not sidecar.exists():
        raise ValueError(f"{name} carries no config stamp: it was not written by core.io")
    _stale(load(CONFIG_PATH)[0], name, json.loads(sidecar.read_text()))
    obj = json.loads(path.read_text())
    check_json(name, obj)
    return obj

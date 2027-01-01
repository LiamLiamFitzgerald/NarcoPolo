"""config.yaml -> a read-only mapping plus the SHA-256 of the file."""

import hashlib
import os
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml
from pyproj import Transformer

Config = Mapping[str, Any]
# the repo's config.yaml (= core.io.CONFIG_PATH)
PATH = Path(__file__).resolve().parent.parent / "config.yaml"

# The four feeds whose latest date caps T (A11). P2 writes these into raw/manifest.json["latest"].
_FEEDS = ("radar", "gfw_presence", "gfw_sar", "era5")


def _freeze(x: Any) -> Any:
    if isinstance(x, dict):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, list):
        return tuple(_freeze(v) for v in x)
    return x


def load(path: str | Path = "config.yaml") -> tuple[Config, str]:
    """The file's values, moved to the study area $NARCO_AREA if that is set, and a hash of both."""
    raw = Path(path).read_bytes()
    cfg, area = yaml.safe_load(raw), os.environ.get("NARCO_AREA")
    if area:
        cfg, raw = _in_area(cfg, area), raw + area.encode()
    return _freeze(cfg), hashlib.sha256(raw).hexdigest()


def _in_area(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    """cfg with region_bbox, epsg, x0 and y0 of areas.<name> (#641); everything else is the same everywhere."""
    if name not in cfg["areas"]:
        raise ValueError(
            f"NARCO_AREA={name!r} is not in config areas ({', '.join(cfg['areas'])}); unset it for West Cork"
        )
    b = cfg["areas"][name]
    epsg = 32601 + int((b["lon_min"] + b["lon_max"]) / 2 + 180) // 6  # UTM, northern hemisphere
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(
        [b["lon_min"], b["lon_max"]] * 2, [b["lat_min"]] * 2 + [b["lat_max"]] * 2
    )
    x0, y0 = (int(min(v) // 10_000) * 10_000 for v in (x, y))
    return {**cfg, "region_bbox": b, "epsg": epsg, "x0": x0, "y0": y0}


class Section(Mapping[str, Any]):
    """One top-level block of config.yaml, read-only. Every value lives in config.yaml, so a missing key raises
    KeyError naming it; `get` raises too rather than return a default (#425)."""

    def __init__(self, name: str, block: Mapping[str, Any]):
        self.name, self._block = name, block

    def __getitem__(self, key: str) -> Any:
        try:
            return self._block[key]
        except KeyError:
            raise KeyError(f"config.yaml has no {self.name}.{key}") from None

    def get(self, key: str, default: Any = None) -> Any:
        return self[key]

    def __iter__(self):
        return iter(self._block)

    def __len__(self) -> int:
        return len(self._block)


def section(cfg: Config, name: str) -> Section:
    """cfg[name] as a Section; KeyError if config.yaml has no such block."""
    if name not in cfg:
        raise KeyError(f"config.yaml has no block {name!r}")
    return Section(name, _freeze(dict(cfg[name])))


def latest_dates(manifest: Mapping[str, Any]) -> dict[str, date]:
    """The latest date of each feed, from raw/manifest.json["latest"]; KeyError if a feed is missing."""
    latest = manifest["latest"]
    return {f: date.fromisoformat(latest[f]) for f in _FEEDS}


def snapshot_date(manifest: Mapping[str, Any]) -> date:
    """T = the earliest of the four feeds' latest dates; later days would count as 'looked, saw nothing'."""
    return min(latest_dates(manifest).values())

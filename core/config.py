"""config.yaml -> a read-only mapping plus the SHA-256 of the file."""

import hashlib
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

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
    raw = Path(path).read_bytes()
    return _freeze(yaml.safe_load(raw)), hashlib.sha256(raw).hexdigest()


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

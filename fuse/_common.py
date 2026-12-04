"""Private: P6 parameters and the provenance of an input stage file (tach forbids importing detectors/)."""

import json

import pyarrow.parquet as pq

from core import io
from core.config import load, section

_CFG = load(io.CONFIG_PATH)[0]
PARAMS = section(_CFG, "p6")
RADAR_HISTORY_DAYS = int(_CFG["radar_history_days"])  # T - 89 .. T (shared.md, Global settings)


def _provenance(name: str) -> str:
    """'simulated' or 'real', read from the stamp core.io wrote on a parquet stage file."""
    meta = pq.read_schema(io.stage_path(name)).metadata or {}
    return json.loads(meta[b"narco"])["provenance"]

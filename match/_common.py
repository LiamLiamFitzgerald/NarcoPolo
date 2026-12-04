"""P4 match parameters and the grid: docs/specs/P4.md Parameters, read from config.yaml's `p4` block.
Kept apart from detect/_common.py on purpose: tach lets match/ import only core."""

import numpy as np

from core import io
from core.config import load, section
from core.grid import FINE, cell_index
from core.grid import cell_id as _cell_id

CFG = section(load(io.CONFIG_PATH)[0], "p4")

KN_TO_MS = 0.514444
RAW_ID_COLUMNS = {"ship_id", "mmsi", "imo", "call_sign", "callsign", "name", "vessel_name", "ssvid"}


def cell_ids(x_m, y_m) -> np.ndarray:
    """2 km cell id (core.grid, the format every stage file uses) of each position in EPSG:32629."""
    ix, iy = cell_index(x_m, y_m, FINE)
    return np.array(
        [_cell_id(int(a), int(b), FINE) for a, b in zip(ix, iy, strict=True)], dtype=object
    )

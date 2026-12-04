"""P4 detect parameters and the grid: docs/specs/P4.md Parameters, read from config.yaml's `p4` block."""

import numpy as np

from core import io
from core.config import load, section
from core.grid import FINE, cell_index
from core.grid import cell_id as _cell_id

CFG = section(load(io.CONFIG_PATH)[0], "p4")


def cell_ids(x_m, y_m) -> np.ndarray:
    """2 km cell id (core.grid, the format every stage file uses) of each position in EPSG:32629."""
    ix, iy = cell_index(x_m, y_m, FINE)
    return np.array(
        [_cell_id(int(a), int(b), FINE) for a, b in zip(ix, iy, strict=True)], dtype=object
    )

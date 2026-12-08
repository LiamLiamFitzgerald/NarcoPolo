"""Private: P6 parameters and the provenance of an input stage file (tach forbids importing detectors/)."""

from core import io
from core.config import load, section

_CFG = load(io.CONFIG_PATH)[0]
PARAMS = section(_CFG, "p6")
RADAR_HISTORY_DAYS = int(_CFG["radar_history_days"])  # T - 89 .. T (shared.md, Global settings)

"""P4 match parameters: docs/specs/P4.md Parameters, read from config.yaml's `p4` block.
Kept apart from detect/_common.py on purpose: tach lets match/ import only core."""

from core import io
from core.config import load, section

CFG = section(load(io.CONFIG_PATH)[0], "p4")

KN_TO_MS = 0.514444
RAW_ID_COLUMNS = {"ship_id", "mmsi", "imo", "call_sign", "callsign", "name", "vessel_name", "ssvid"}

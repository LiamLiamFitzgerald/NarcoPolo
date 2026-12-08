"""P4 detect parameters: docs/specs/P4.md Parameters, read from config.yaml's `p4` block."""

from core import io
from core.config import load, section

CFG = section(load(io.CONFIG_PATH)[0], "p4")

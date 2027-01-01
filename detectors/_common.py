"""Private: P6 parameters and the provenance of an input stage file."""

from core import io
from core.config import load, section

# cusum_h is not in the spec (#124). D2: the smallest h with <= cusum_alarms_per_quarter alarms per observed
# cell-quarter on null-regime simulator runs (detectors/tests/test_scores.py::_calibrate_h): 0.50 on seed 1, 0.53 on seed 2, so 0.5 stays.
# test_cusum_h_is_calibrated_on_a_null_simulator_run checks it.
PARAMS = section(load(io.CONFIG_PATH)[0], "p6")

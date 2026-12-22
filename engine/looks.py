"""The looks table (engine/looks): one row per cell and day that a radar pass covered in usable conditions.

Columns: cell_id, date, exposure (covered share x calm, from coverage/exposure), p_detect (from detect_prob /
reports/detect_prob.json for the size mix), y (radar detections that day), ais_hours (AIS vessel-hours in the
cell that day, the known layer's label). Cell-days with no pass have no row (Design principle 4).
"""

import pandas as pd

from core.split import Split


def build(split: Split) -> pd.DataFrame:
    """Read coverage/exposure, match/events and reference/presence_2km; return engine/looks rows up to the cutoff.

    Raise if a needed stage file is missing; never return an empty frame that looks real. Known-answer test:
    test_looks.py.
    """
    raise NotImplementedError("looks.build (#481 fill issue: looks table)")

"""The three maps you can look at (engine/maps, spec "Maps to look at"): known, residual, ignorance.

One row per cell and season ("all", "DJF", "MAM", "JJA", "SON"). A cell with fewer than engine.min_looks_trusted
looked days has trusted = False: it belongs on the ignorance map and is never shown as unusual.
"""

import pandas as pd

from engine.layers import Fit


def build(model: Fit, looks: pd.DataFrame, regions: pd.Series, min_looks: int) -> pd.DataFrame:
    """engine/maps rows: cell_id, season, known_rate, residual_rate, residual_lo, residual_hi, looks, trusted.

    Rates are activity per looked day (before exposure x p_detect). Known-answer test: test_maps.py.
    """
    raise NotImplementedError("maps.build (#481 fill issue: maps)")

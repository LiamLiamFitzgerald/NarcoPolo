"""Layer 3, regions (engine/regions): cells grouped into connected shapes that behave alike.

Counts are aggregated per region so a few hundred detections a week are enough to learn from; maps stay per cell.
"""

import pandas as pd


def cluster(cells: pd.DataFrame, features: pd.DataFrame, n_regions: int, seed: int) -> pd.Series:
    """region_id per cell_id: n_regions connected clusters of cells with similar features.

    cells: cell_id, x_m, y_m (the 2 km level of reference/cells). features: cell_id plus numeric columns
    (e.g. AIS hours, detections per looked day). Neighbours = cells sharing an edge. Deterministic for a seed.
    n_regions comes from config engine.n_regions (raise if null). Known-answer test: test_regions.py.
    """
    raise NotImplementedError("regions.cluster (#481 fill issue: regions)")

"""Layer 4 (static, no movement): known layers + residual, fitted jointly (spec "Core idea").

    E[y] = (beta . known_covariates + residual[region]) x exposure x p_detect,   beta >= 0, residual >= 0

The residual has the same prior everywhere (config engine.residual_prior_rate). Fitting jointly means the result
does not depend on the order layers are removed; fitting beta on AIS-labelled covariates keeps the known layer
from soaking up unexplained activity next to it.
"""

from dataclasses import dataclass

import pandas as pd

from core.split import Split


@dataclass(frozen=True)
class Fit:
    beta: dict[str, float]  # detections per unit of each known covariate (e.g. per AIS vessel-hour)
    residual: (
        pd.DataFrame
    )  # region_id, rate, lo, hi, looks: residual activity per region with its interval


def fit(
    looks: pd.DataFrame, regions: pd.Series, split: Split, interval: float, prior_rate: float
) -> Fit:
    """Joint non-negative Poisson fit. Raises on looks at or after split.cutoff (split.assert_train first): callers pass
    split.train(looks). Every residual has the same exponential prior with mean prior_rate (engine.residual_prior_rate).

    looks: engine/looks rows. regions: region_id per cell_id. Known covariates = config engine.known_layers.
    Known-answer test: test_layers.py (residual recovered and not absorbed by the known layer next to it).
    """
    raise NotImplementedError("layers.fit (#481 fill issue: known layers + residual)")


def expected(model: Fit, looks: pd.DataFrame, regions: pd.Series) -> pd.DataFrame:
    """Per look: mu_known and mu_residual (expected detections from each part), same index as looks."""
    raise NotImplementedError("layers.expected (#481 fill issue: known layers + residual)")

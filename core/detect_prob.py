"""Apply the fitted small-boat detection curve (validate.detect_prob fits it and writes reports/detect_prob.json)."""

from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd

TERMS = {
    "log_length_m": lambda b: np.log(b["length_m"]),
    "length_m": lambda b: b["length_m"],
    "wind_ms": lambda b: b["wind_ms"],
    "incidence_deg": lambda b: b["incidence_deg"],
}


def p_detect(fit: Mapping[str, Any], frame: Mapping[str, Any] | pd.DataFrame) -> np.ndarray:
    """The curve's probability for each boat in frame; a term the frame lacks raises KeyError."""
    c = fit["coef"]
    eta = c["const"]["b"] + sum(
        c[t]["b"] * np.asarray(TERMS[t](frame), float) for t in c if t != "const"
    )
    return 1 / (1 + np.exp(-eta))


def mean_p(
    fit: Mapping[str, Any], wind_ms, edges: Sequence[float], weights: Sequence[float] | None
) -> np.ndarray:
    """p̄_detect at each wind: the length-mix-weighted mean of p over each bin; NaN without a mix."""
    wind = np.asarray(wind_ms, float)
    if weights is None:
        return np.full(wind.shape, np.nan)
    per_bin = [
        p_detect(fit, {"length_m": np.linspace(lo, hi, 21), "wind_ms": wind[..., None]}).mean(
            axis=-1
        )
        for lo, hi in pairwise(edges)
    ]
    return np.tensordot(np.asarray(weights, float), per_bin, axes=1) / np.sum(weights)

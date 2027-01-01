"""The three maps you can look at (engine/maps, spec "Maps to look at"): known, residual, ignorance.

One row per view (every boat, or only those without AIS: #582), cell and season ("all", "DJF", "MAM", "JJA", "SON"). A cell with fewer than engine.min_looks_trusted
looked days, or a season's share of that number, has trusted = False: it belongs on the ignorance map and is never shown as unusual.

The residual is estimated cell by cell, not copied from the region: a hotspot of a few cells would be averaged away in
a region of a hundred (#488). Every cell starts from the same prior, wherever it is.
Each season has its own prior, learned from the whole sea in that season: winter has fewer boats than summer, so the
year's average made quiet winter cells look busier than they are (#652).
"""

import numpy as np
import pandas as pd

from engine.layers import Fit, known_rate, learn_prior, residual_rates, season

_MONTHS = {
    "all": range(1, 13),
    "DJF": (12, 1, 2),
    "MAM": (3, 4, 5),
    "JJA": (6, 7, 8),
    "SON": (9, 10, 11),
}


def build(
    model: Fit,
    looks: pd.DataFrame,
    regions: pd.Series,
    min_looks: int,
    interval: float,
    prior_rate: float,
    prior_shape: float = 1.0,
    view: str = "all",
) -> pd.DataFrame:
    """engine/maps rows of one view (looks.views): view, cell_id, season, known_rate, residual_rate, residual_lo, residual_hi, looks, trusted.

    Every cell in regions gets a row per season, looked at or not. Rates are activity per looked day (before
    exposure x p_detect); for "all", on a day of average season. A cell never looked at that season has an unknown (NaN) known_rate and the prior as its
    residual. prior_rate and prior_shape (layers.learn_prior) are for "all", and for a season nobody looked in.
    min_looks is for "all"; a season needs the same part of it as the season has of an average cell's looks. looks must be the ones the model was fitted on, or earlier. Known-answer test: test_maps.py.
    """
    if not looks["cell_id"].isin(regions.index).all():
        raise ValueError("looks contain cells that have no region")
    looks = looks.assign(
        known=known_rate(model, looks),
        wave=season(model, looks),
        seen=looks["exposure"] * looks["p_detect"],
        month=pd.to_datetime(looks["date"]).dt.month,
    )
    order = {cell: i for i, cell in enumerate(regions.index)}
    looks = looks.assign(place=looks["cell_id"].map(order))
    parts = []
    for name, months in _MONTHS.items():
        lk = looks[looks["month"].isin(months)]
        n = np.bincount(lk["place"], minlength=len(order))
        prior = prior_shape, prior_rate
        if (
            name == "all"
        ):  # the whole sea's season divided out: a cell looked at mostly in summer is not busier for it
            wave = lk["wave"]
            seen = lk["place"], lk["y"], lk["known"] / wave, lk["seen"] * wave, len(order)
        else:
            seen = lk["place"], lk["y"], lk["known"], lk["seen"], len(order)
            if len(lk):
                prior = learn_prior(*seen)
        rate, lo, hi = residual_rates(*seen, interval, prior[1], prior[0])
        parts.append(
            pd.DataFrame(
                {
                    "view": view,
                    "cell_id": regions.index,
                    "season": name,
                    "known_rate": lk.groupby("place")["known"]
                    .mean()
                    .reindex(range(len(order)))
                    .to_numpy(),
                    "residual_rate": rate,
                    "residual_lo": lo,
                    "residual_hi": hi,
                    "looks": n,
                    "trusted": (n > 0) & (n * len(looks) >= min_looks * len(lk)),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)

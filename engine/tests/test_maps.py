"""The three maps: residual shows where it was planted, and cells with few looks are never shown as unusual."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from core.schemas import check
from core.split import Split
from engine.layers import Fit, fit
from engine.maps import build
from sim.worlds import known_plus_residual, small_hotspot


def test_maps_match_the_schema_and_hide_untrusted_cells():
    w = known_plus_residual(0, n_days=730, beta=0.05, hotspot_rate=0.5)
    split = Split(cutoff=date(2025, 1, 1) + timedelta(days=700))
    m = fit(split.train(w.looks), w.truth["regions"], split, 0.9, prior_rate=0.5)
    out = check("engine/maps", build(m, w.looks, w.truth["regions"], 60, 0.9, prior_rate=0.5))
    assert set(out["season"]) == {"all", "DJF", "MAM", "JJA", "SON"}
    assert (out.loc[~out["trusted"], "looks"] < 60).all()
    hot = w.truth["residual"].idxmax()
    top = (
        out[(out["season"] == "all") & out["trusted"]]
        .nlargest(1, "residual_rate")["cell_id"]
        .iat[0]
    )
    assert w.truth["regions"][top] == hot


def test_a_small_hotspot_stands_out_in_its_own_cells():
    """3 hot cells in a 100-cell region (#488): over 20 worlds the map's top 3 are mostly the planted ones."""
    hits = 0
    for seed in range(20):
        w = small_hotspot(seed, side=10, n_days=730, normal=0.05, extra=1.0)
        one_region = pd.Series("r0", index=w.cells["cell_id"])
        out = build(
            Fit({"ais_hours": 0.0}, pd.DataFrame()), w.looks, one_region, 60, 0.9, prior_rate=0.5
        )
        top = out[out["season"] == "all"].nlargest(3, "residual_rate")["cell_id"]
        hits += len(set(top) & w.truth["hot"])
    assert hits >= 54  # 90% of 60


def test_a_cell_never_looked_at_is_ignorance_not_zero():
    w = known_plus_residual(0, n_days=365, beta=0.05, hotspot_rate=0.5)
    cell = w.cells["cell_id"].iat[0]
    seen = w.looks[w.looks["cell_id"] != cell]
    out = check(
        "engine/maps",
        build(
            Fit({"ais_hours": 0.05}, pd.DataFrame()),
            seen,
            w.truth["regions"],
            1,
            0.9,
            prior_rate=0.5,
        ),
    )
    assert len(out) == 5 * len(w.cells)
    mine = out[out["cell_id"] == cell]
    assert (mine["looks"] == 0).all() and not mine["trusted"].any()
    assert mine["known_rate"].isna().all()
    assert np.allclose(mine["residual_rate"], 0.5, rtol=0.02)  # the prior, at its full width
    with pytest.raises(ValueError, match="no region"):
        build(
            Fit({"ais_hours": 0.05}, pd.DataFrame()),
            w.looks,
            w.truth["regions"].iloc[1:],
            1,
            0.9,
            0.5,
        )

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
    assert ((out["looks"] >= 60) == out["trusted"])[out["season"] == "all"].all()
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
    year = mine[mine["season"] == "all"]
    assert np.allclose(year["residual_rate"], 0.5, rtol=0.02)  # the prior, at its full width
    with pytest.raises(ValueError, match="no region"):
        build(
            Fit({"ais_hours": 0.05}, pd.DataFrame()),
            w.looks,
            w.truth["regions"].iloc[1:],
            1,
            0.9,
            0.5,
        )


def test_each_season_starts_from_its_own_average_and_trust_follows_its_looks():
    """#652: 0.5 boats per look in winter and 2 otherwise, everywhere. A cell nobody looked at in a season gets that
    season's average, and a third of the year's looks is trusted at a third of min_looks."""
    w = known_plus_residual(0, n_days=360, beta=0.0, hotspot_rate=0.0)
    days = pd.to_datetime(w.looks["date"])
    winter = days.dt.month.isin([12, 1, 2])
    rng = np.random.default_rng(0)
    seen = w.looks["exposure"] * w.looks["p_detect"]
    lk = w.looks.assign(y=rng.poisson(np.where(winter, 0.5, 2.0) * seen).astype(float))
    blind, thin = w.cells["cell_id"].iloc[:2]
    lk = lk[lk["cell_id"] != blind]
    of_thin = lk.index[(lk["cell_id"] == thin) & winter[lk.index]]
    lk = lk.drop(of_thin[2:])  # two winter looks left
    n = lk[~lk["cell_id"].isin([thin])].groupby("cell_id").size().iat[0]
    out = build(Fit({"ais_hours": 0.0}, pd.DataFrame()), lk, w.truth["regions"], n // 2, 0.9, 1.6)
    out = out.set_index(["cell_id", "season"])
    assert out.loc[(blind, "DJF"), "residual_rate"] == pytest.approx(0.5, rel=0.1)
    assert out.loc[(blind, "JJA"), "residual_rate"] == pytest.approx(2.0, rel=0.1)
    assert not out.loc[blind, "trusted"].any()
    assert not out.loc[(thin, "DJF"), "trusted"] and out.loc[(thin, "JJA"), "trusted"]
    rest = out[~out.index.isin([blind, thin], level=0)]
    assert (
        rest["trusted"].all() and (rest["looks"] < n // 2)[rest.index.isin(["DJF"], level=1)].all()
    )

"""The three maps: residual shows where it was planted, and cells with few looks are never shown as unusual."""

from datetime import date, timedelta

import pytest

from core.schemas import check
from core.split import Split
from engine.layers import fit
from engine.maps import build
from sim.worlds import known_plus_residual

stub = pytest.mark.xfail(
    raises=NotImplementedError, strict=True, reason="stub until its #481 fill issue lands"
)


@stub
def test_maps_match_the_schema_and_hide_untrusted_cells():
    w = known_plus_residual(0, n_days=730, beta=0.05, hotspot_rate=0.5)
    split = Split(cutoff=date(2025, 1, 1) + timedelta(days=700))
    m = fit(split.train(w.looks), w.truth["regions"], split, 0.9, prior_rate=0.05)
    out = check("engine/maps", build(m, w.looks, w.truth["regions"], min_looks=60))
    assert set(out["season"]) == {"all", "DJF", "MAM", "JJA", "SON"}
    assert (out.loc[~out["trusted"], "looks"] < 60).all()
    hot = w.truth["residual"].idxmax()
    top = (
        out[(out["season"] == "all") & out["trusted"]]
        .nlargest(1, "residual_rate")["cell_id"]
        .iat[0]
    )
    assert w.truth["regions"][top] == hot

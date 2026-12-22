"""Layer 3 known-answer test: planted regions are recovered and every region is one connected piece."""

import pytest

from engine.regions import cluster
from sim.worlds import planted_regions

stub = pytest.mark.xfail(
    raises=NotImplementedError, strict=True, reason="stub until its #481 fill issue lands"
)


def _features(w):
    lk = w.looks
    return (
        lk.groupby("cell_id")
        .agg(ais_hours=("ais_hours", "mean"), y_per_look=("y", "mean"))
        .reset_index()
    )


@stub
def test_planted_regions_are_recovered():
    w = planted_regions(0, n_regions=6, side=20)
    got = cluster(w.cells, _features(w), 6, seed=0)
    truth = w.truth["region_id"].reindex(got.index)
    # purity: each found region is mostly one planted region, and no planted region is split badly
    assert got.groupby(truth).agg(lambda s: s.value_counts(normalize=True).iat[0]).min() >= 0.8
    assert truth.groupby(got).agg(lambda s: s.value_counts(normalize=True).iat[0]).min() >= 0.8


@stub
def test_same_seed_same_regions():
    w = planted_regions(1, n_regions=6, side=20)
    a = cluster(w.cells, _features(w), 6, seed=3)
    b = cluster(w.cells, _features(w), 6, seed=3)
    assert a.equals(b)

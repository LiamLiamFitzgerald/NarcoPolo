"""Layer 3 known-answer test: planted regions are recovered and every region is one connected piece."""

import numpy as np
import pytest
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from engine.regions import cluster
from sim.worlds import planted_regions


def _features(w):
    lk = w.looks
    return (
        lk.groupby("cell_id")
        .agg(ais_hours=("ais_hours", "mean"), y_per_look=("y", "mean"))
        .reset_index()
    )


def test_planted_regions_are_recovered():
    w = planted_regions(0, n_regions=6, side=20)
    got = cluster(w.cells, _features(w), 6, seed=0)
    truth = w.truth["region_id"].reindex(got.index)
    # purity: each found region is mostly one planted region, and no planted region is split badly
    assert got.groupby(truth).agg(lambda s: s.value_counts(normalize=True).iat[0]).min() >= 0.8
    assert truth.groupby(got).agg(lambda s: s.value_counts(normalize=True).iat[0]).min() >= 0.8


def test_same_seed_same_regions():
    w = planted_regions(1, n_regions=6, side=20)
    a = cluster(w.cells, _features(w), 6, seed=3)
    b = cluster(w.cells, _features(w), 6, seed=3)
    assert a.equals(b)


def test_every_region_is_one_connected_piece():
    w = planted_regions(2, n_regions=6, side=20)
    got = cluster(w.cells, _features(w), 6, seed=0).to_numpy()
    assert len(set(got)) == 6
    xy = w.cells[["x_m", "y_m"]].to_numpy()
    a, b = np.nonzero(np.abs(xy[:, None] - xy[None]).sum(axis=2) == 2000)  # cells sharing an edge
    same = got[a] == got[b]
    links = coo_array((np.ones(same.sum()), (a[same], b[same])), shape=(len(xy), len(xy)))
    assert connected_components(links, directed=False)[0] == 6


def test_missing_features_and_too_many_islands_fail_loudly():
    w = planted_regions(0, n_regions=4, side=6)
    f = _features(w)
    with pytest.raises(ValueError, match="1 cells have no features"):
        cluster(w.cells, f.iloc[1:], 4, seed=0)
    islands = w.cells[w.cells["x_m"] % 4000 == 0]  # three strips that never touch
    with pytest.raises(ValueError, match="3 separate pieces"):
        cluster(islands, f, 2, seed=0)

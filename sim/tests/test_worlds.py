"""The planted worlds keep the engine/looks shape and the rules the engine depends on."""

import pytest

from core.schemas import check
from sim.worlds import constant_rate, known_plus_residual, planted_regions, recurring_burst

stub = pytest.mark.xfail(
    raises=NotImplementedError, strict=True, reason="stub until its #481 fill issue lands"
)

WORLDS = [
    lambda: constant_rate(0, n_cells=4, n_days=120, rate=0.3),
    lambda: planted_regions(0, n_regions=4, side=10),
    lambda: known_plus_residual(0, n_days=120, beta=0.05, hotspot_rate=0.5),
    lambda: recurring_burst(0, n_regions=4, n_days=120, extra=5.0, period_days=29.53),
]


@stub
@pytest.mark.parametrize("make", WORLDS)
def test_world_looks_are_valid_sparse_and_include_empty_looks(make):
    w = make()
    check("engine/looks", w.looks)
    per_cell = w.looks.groupby("cell_id").size()
    assert (per_cell < 120 / 3).all()  # a look every few days, not daily
    assert (w.looks["y"] == 0).mean() > 0.2
    assert (w.looks["p_detect"] < 0.1).any()


@stub
def test_same_seed_same_world():
    a = recurring_burst(5, n_regions=4, n_days=120, extra=5.0, period_days=None)
    b = recurring_burst(5, n_regions=4, n_days=120, extra=5.0, period_days=None)
    assert a.looks.equals(b.looks)

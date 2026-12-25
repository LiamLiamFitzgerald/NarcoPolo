"""The forecast (#612): neighbours lend evidence only where neighbours are alike, and next week comes out right."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from core.schemas import check
from core.split import Split
from engine import forecast, layers

SIDE, CELL = 16, 2000


def _sea(seed: int, reach_m: float, n_looks: int = 60):
    """16 x 16 cells, each with its own rate: a gamma field smooth over reach_m, or unrelated from cell to cell at 0.
    One cell has no look at all. Returns place, y, seen, centres, true rates."""
    rng = np.random.default_rng(seed)
    ix = np.arange(SIDE * SIDE)
    xy = np.c_[ix // SIDE, ix % SIDE] * float(CELL)
    field = rng.normal(size=len(ix))
    if reach_m:
        d2 = ((xy[:, None] - xy[None]) ** 2).sum(axis=2)
        w = np.exp(-d2 / (2 * reach_m**2))
        field = w @ field / np.sqrt((w**2).sum(axis=1))
    rate = 0.05 * np.exp(1.2 * field)
    place = np.repeat(ix[1:], n_looks)
    return place, rng.poisson(rate[place]).astype(float), np.ones(len(place)), xy, rate


def _error(guess: np.ndarray, rate: np.ndarray) -> float:
    return float(np.abs(np.log(guess / rate)).mean())


def test_neighbours_help_where_the_sea_is_smooth_and_are_ignored_where_it_is_not():
    smooth, rough = [], []
    for seed in range(5):
        place, y, seen, xy, rate = _sea(seed, 5000)
        got = forecast.neighbours(place, y, np.zeros(len(y)), seen, xy)
        smooth.append(_error(got, rate) / _error(np.full(len(xy), y.mean()), rate))
        place, y, seen, xy, rate = _sea(seed, 0)
        got = forecast.neighbours(place, y, np.zeros(len(y)), seen, xy)
        rough.append(np.std(np.log(got)))
    assert np.mean(smooth) < 0.7  # a third closer to the truth than the sea's average
    assert (
        np.mean(rough) < 0.35
    )  # next to nothing borrowed: close to one rate for all (spread 1.2 in truth)


def test_a_cells_own_count_is_not_in_what_its_neighbours_suggest():
    place, y, seen, xy, _ = _sea(0, 5000)
    known = np.zeros(len(y))
    mine = place == 100
    before = forecast.neighbours(place, y, known, seen, xy)
    # same total elsewhere and the same distance: only its own suggestion may not move with its own boats
    after = forecast.neighbours(place, np.where(mine, y + 5, y), known, seen, xy)
    moved = np.abs(np.log(after / before))
    assert moved[100] < np.sort(moved)[-5:].min()
    with pytest.raises(ValueError, match="nothing left"):
        forecast.neighbours(place, np.zeros(len(y)), known, seen, xy)


def test_next_week_holds_what_was_planted():
    """Two years, 0.02 boats per look in half the cells and 0.2 in the other half, three times as many in summer, plus
    0.01 per AIS hour: next week's total is right in January and in July, and every row fits the schema."""
    ids = [f"2000_{i}_{j}" for i in range(8) for j in range(8)]
    regions = pd.Series([f"r{int(c.split('_')[1]) // 2}" for c in ids], index=ids, name="region_id")
    rng = np.random.default_rng(0)
    for cutoff in (date(2027, 1, 4), date(2027, 7, 5)):
        days = [cutoff - timedelta(days=730 - k) for k in range(0, 730, 2)]
        lk = pd.MultiIndex.from_product([days, ids], names=["date", "cell_id"]).to_frame(
            index=False
        )
        angle = 2 * np.pi * pd.to_datetime(lk["date"]).dt.day_of_year / 365.25
        wave = np.exp(-np.log(3) / 2 * np.cos(angle))
        base = np.where(lk["cell_id"].str.split("_").str[1].astype(int) < 4, 0.02, 0.2)
        lk = lk.assign(exposure=1.0, p_detect=1.0, ais_hours=rng.gamma(1.0, 2.0, len(lk)))
        lk["y"] = rng.poisson(base * wave + 0.01 * lk["ais_hours"]).astype(float)
        split = Split(cutoff=cutoff)
        model = layers.fit(lk, regions, split, 0.9, 0.5)
        out = check("engine/forecast", forecast.ahead(lk, regions, {"all": model}, split, 0.9, 7))
        assert len(out) == 7 * 64 and out["date"].min() == cutoff
        level = np.exp(
            -np.log(3) / 2 * np.cos(2 * np.pi * (cutoff.timetuple().tm_yday + 3) / 365.25)
        )
        truth = 7 * 64 * (0.11 * level + 0.02)
        assert (out["known"] + out["residual"]).sum() == pytest.approx(truth, rel=0.12)
        assert (
            (out["residual_lo"] <= out["residual"]) & (out["residual"] <= out["residual_hi"])
        ).all()
        late = lk.assign(date=[*lk["date"][:-1], cutoff])
        with pytest.raises(ValueError):
            forecast.ahead(late, regions, {"all": model}, split, 0.9, 7)

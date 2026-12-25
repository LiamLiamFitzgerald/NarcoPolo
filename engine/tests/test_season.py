"""The yearly wave on the residual (#591): recovered when planted, and never a place for one region's burst to hide."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from core.split import Split
from engine import evidence, layers
from sim.worlds import known_plus_residual

SPLIT = Split(cutoff=date(2027, 6, 1))


def _world(seed: int, sine: float, cosine: float) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """known_plus_residual's looks with detections redrawn: its AIS ground, 1 boat per look elsewhere, times a wave."""
    w = known_plus_residual(seed, n_days=730, beta=0.05, hotspot_rate=0.5)
    lk = w.looks
    angle = 2 * np.pi * pd.to_datetime(lk["date"]).dt.day_of_year / 365.25
    wave = np.asarray(np.exp(sine * np.sin(angle) + cosine * np.cos(angle)))
    seen = (lk["exposure"] * lk["p_detect"]).to_numpy()
    mu = (0.05 * lk["ais_hours"].to_numpy() + wave) * seen
    y = np.random.default_rng(seed).poisson(mu).astype(float)
    return lk.assign(y=y), w.truth["regions"], wave / np.average(wave, weights=seen)


def test_a_planted_season_comes_back_and_none_stays_none():
    lk, regions, wave = _world(1, 0.3, -0.6)
    m = layers.fit(lk, regions, SPLIT, 0.9, 0.5)
    got = layers.season(m, lk)
    assert m.season[1:] == pytest.approx((0.3, -0.6), abs=0.08)
    assert np.allclose(got, wave, rtol=0.15)
    assert np.average(got, weights=lk["exposure"] * lk["p_detect"]) == pytest.approx(1, abs=1e-3)
    assert m.beta["ais_hours"] == pytest.approx(0.05, rel=0.2)
    assert layers.expected(m, lk, regions).to_numpy().sum() == pytest.approx(
        lk["y"].sum(), rel=0.02
    )
    even, _, _ = _world(1, 0, 0)
    flat = layers.season(layers.fit(even, regions, SPLIT, 0.9, 0.5), even)
    assert np.ptp(flat) < 0.2


def test_a_year_with_months_missing_has_no_season():
    lk, regions, _ = _world(1, 0.3, -0.6)
    day = pd.to_datetime(lk["date"])
    short = lk[day < day.min() + pd.Timedelta(days=330)]
    assert layers.fit(short, regions, SPLIT, 0.9, 0.5).season == (0.0, 0.0, 0.0)


def test_a_busy_summer_everywhere_is_not_a_burst_but_one_regions_own_is():
    """At 5% per kind and region: without a season most regions flag their summer as a burst, with it few do. A
    month at 4 times the usual in one region is still found on top of it."""
    lk, regions, _ = _world(2, 0.0, -0.8)

    def bursts(looks: pd.DataFrame, yearly: bool) -> pd.Series:
        m = layers.fit(looks, regions, SPLIT, 0.9, 0.5, yearly=yearly)
        t = evidence.table(
            looks, regions, layers.expected(m, looks, regions), [29.53], [5], 0.1, 199,
            np.random.default_rng(0), 1e-3,  # no neighbours (#673): this is about the season
            season=layers.season(m, looks),
        )  # fmt: skip
        return t[t["kind"] == "burst"].set_index("region_id")["flag"]

    assert bursts(lk, yearly=False).mean() > 0.7
    assert bursts(lk, yearly=True).mean() <= 0.25
    day = pd.to_datetime(lk["date"])
    calm = bursts(lk, yearly=True)
    one = calm.index[~calm][0]
    here = (lk["cell_id"].map(regions) == one) & day.between("2026-03-01", "2026-03-30")
    assert here.any()
    assert bursts(lk.assign(y=lk["y"].where(~here, 4 * lk["y"])), yearly=True)[one]

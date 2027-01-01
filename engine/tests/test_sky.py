"""Sun and moon against published worked examples and eclipses."""

import numpy as np
import pandas as pd
import pytest

from engine.sky import HORIZON_DEG, SYNODIC, lunar, moon_clock, moon_phase, sun_altitude


def _t(*times: str) -> pd.Series:
    return pd.Series(pd.to_datetime(list(times), utc=True))


def test_sun_altitude_matches_the_nrel_worked_example():
    """NREL's Solar Position Algorithm report: Golden, Colorado, 17 October 2003, 39.872 degrees before refraction."""
    got = sun_altitude(_t("2003-10-17T19:30:30Z"), [-105.1786], [39.742476])
    assert got[0] == pytest.approx(39.872, abs=0.02)


def test_the_sun_is_up_at_noon_and_down_at_midnight_in_west_cork():
    t = _t("2026-06-21T12:30Z", "2026-12-21T12:30Z", "2026-06-21T00:30Z", "2026-12-21T07:00Z")
    up = sun_altitude(t, [-9.5] * 4, [51.4] * 4)
    assert (up > HORIZON_DEG).tolist() == [True, True, False, False]
    assert up[:2] == pytest.approx([90 - 51.4 + 23.44, 90 - 51.4 - 23.44], abs=0.2)


def test_moon_phase_matches_eclipses_and_meeus():
    new = moon_phase(_t("2024-04-08T18:21Z", "2026-08-12T17:37Z"))  # total solar eclipses
    full = moon_phase(_t("2025-03-14T06:55Z", "2026-03-03T11:38Z"))  # total lunar eclipses
    assert np.abs((new + 0.5) % 1 - 0.5).max() < 0.003 and np.abs(full - 0.5).max() < 0.003
    phase = moon_phase(_t("1992-04-12T00:00Z"))[0]  # Meeus, example 48.a: 0.68 lit, before full
    assert (1 - np.cos(2 * np.pi * phase)) / 2 == pytest.approx(0.68, abs=0.005) and phase < 0.5


def test_the_moon_clock_is_a_whole_lunation_at_every_new_moon():
    eclipses = pd.Series(
        pd.to_datetime(["2024-04-08", "2024-10-02", "2026-08-12"])
    )  # solar: new moons
    at = moon_clock(eclipses) / SYNODIC
    assert np.abs(at - at.round()).max() * SYNODIC < 0.5  # they fall within half a day of noon
    assert np.diff(at.round()).tolist() == [6, 23]
    days = pd.Series(pd.date_range("2024-11-29", periods=730))
    clock = moon_clock(days)
    assert (np.diff(clock) > 0.8).all() and (np.diff(clock) < 1.25).all()
    off = clock - np.arange(730)
    assert 0.5 < np.abs(off - off.mean()).max() < 1


def test_only_the_lunation_and_half_of_it_are_lunar_periods():
    assert [p for p in (7, 14, 14.77, 28, 29.53, 30.44, 365.25) if lunar(p)] == [14.77, 29.53]

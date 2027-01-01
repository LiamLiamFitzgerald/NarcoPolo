"""Sun and moon from time and position, by published low-precision formulas. Known-answer tests: test_sky.py.

Tide is not here: it needs a port's measured constants, not a formula (#589). Spring tides follow the moon's phase.
"""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

HORIZON_DEG = -0.833  # the sun's centre at sunrise and sunset: refraction plus its radius (NOAA)

SYNODIC = 29.530589  # days from new moon to new moon, on average (Meeus, chapter 49)


def _days(time_utc: pd.Series) -> np.ndarray:
    """Days since noon on 1 January 2000."""
    since = time_utc - pd.Timestamp("2000-01-01T12:00Z")
    return (since / pd.Timedelta(days=1)).to_numpy(float)


def sun_altitude(time_utc: pd.Series, lon: ArrayLike, lat: ArrayLike) -> np.ndarray:
    """Degrees of the sun's centre above the horizon, without refraction (Astronomical Almanac, about 0.01 degree)."""
    n = _days(time_utc)
    g = np.radians(357.528 + 0.9856003 * n)
    ecliptic = np.radians(280.460 + 0.9856474 * n + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    tilt = np.radians(23.439 - 0.0000004 * n)
    ascension = np.arctan2(np.cos(tilt) * np.sin(ecliptic), np.cos(ecliptic))
    declination = np.arcsin(np.sin(tilt) * np.sin(ecliptic))
    sidereal = np.radians(15 * (18.697374558 + 24.06570982441908 * n) + np.asarray(lon, float))
    north = np.radians(np.asarray(lat, float))
    sine = np.sin(north) * np.sin(declination)
    sine += np.cos(north) * np.cos(declination) * np.cos(sidereal - ascension)
    return np.degrees(np.arcsin(sine))


def moon_phase(time_utc: pd.Series) -> np.ndarray:
    """0 new, 0.25 first quarter, 0.5 full, 0.75 last quarter (Meeus, Astronomical Algorithms, eq. 48.4)."""
    t = _days(time_utc) / 36525
    d = np.radians(297.8501921 + 445267.1114034 * t)  # mean elongation from the sun
    m = np.radians(357.5291092 + 35999.0502909 * t)  # the sun's mean anomaly
    a = np.radians(134.9633964 + 477198.8675055 * t)  # the moon's mean anomaly
    ahead = 6.289 * np.sin(a) - 2.100 * np.sin(m) + 1.274 * np.sin(2 * d - a)
    ahead += 0.658 * np.sin(2 * d) + 0.214 * np.sin(2 * a) + 0.110 * np.sin(d)
    return (np.degrees(d) + ahead) % 360 / 360


def moon_clock(date: pd.Series) -> np.ndarray:
    """Days on the moon's own clock at noon UTC of each date: a multiple of SYNODIC at every true new moon, which
    falls up to 0.8 day off a steady beat."""
    noon = pd.to_datetime(date).dt.tz_localize("UTC") + pd.Timedelta(hours=12)
    phase = moon_phase(noon)
    steady = (297.8501921 + 445267.1114034 * _days(noon) / 36525) / 360
    return (phase + np.round(steady - phase)) * SYNODIC


def lunar(period_days: float) -> float | None:
    """The moon's own period that this one is rounded from, to 0.01 day: a lunation, or half of one (spring to spring
    tide). None if it isn't the moon's."""
    return next((p for p in (SYNODIC, SYNODIC / 2) if abs(period_days - p) < 0.01), None)

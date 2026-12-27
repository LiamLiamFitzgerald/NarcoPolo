"""Satellite tracks on which the source failed to match ships to AIS (#676)."""

import numpy as np
import pandas as pd
import pytest

from core.split import Split
from engine import looks as module
from engine.looks import unmatched_tracks, with_detections
from engine.tests.test_looks import START, _gfw_boats


def _sea(seed: int, lost=0.0, dark_fleet=False):
    """20 tracks of about 80 boats, a third without AIS. Beside a broadcasting ship: 40% of boats with AIS and 12% of dark
    ones. Track t0 loses `lost` of its matches; with dark_fleet half its boats are dark ones far from any ship."""
    rng = np.random.default_rng(seed)
    track = np.repeat([f"t{k}" for k in range(20)], rng.poisson(80, 20))
    ais = rng.random(len(track)) > 0.31
    beside = rng.random(len(track)) < np.where(ais, 0.4, 0.12)
    first = track == "t0"
    matched = ais & ~(first & (rng.random(len(track)) < lost))
    if dark_fleet:
        fleet = first & (rng.random(len(track)) < 0.5)
        matched, beside = matched & ~fleet, beside & ~fleet
    return track, matched, beside, 0.05


def test_a_failed_track_is_found_and_sound_ones_are_not():
    assert sum(unmatched_tracks(*_sea(s, lost=0.7)) == ["t0"] for s in range(40)) >= 38
    assert sum(len(unmatched_tracks(*_sea(s))) for s in range(100)) <= 5


def test_a_track_over_truly_dark_boats_is_kept():
    assert sum(len(unmatched_tracks(*_sea(s, dark_fleet=True))) for s in range(40)) <= 2


def test_a_harmless_difference_between_busy_tracks_is_kept():
    """Rías Baixas: thousands of boats per track, and one with 8% of its matches lost. Chance cannot explain it, but the
    matching works."""
    rng = np.random.default_rng(0)
    track = np.repeat([f"t{k}" for k in range(20)], 3000)
    beside = rng.random(len(track)) < 0.6
    dark = rng.random(len(track)) < np.where(track == "t0", 0.24, 0.16)
    assert unmatched_tracks(track, ~dark, beside, 0.05) == []
    broken = rng.random(len(track)) < np.where(track == "t0", 0.7, 0.16)
    assert unmatched_tracks(track, ~broken, beside, 0.05) == ["t0"]


def test_unknown_matches_say_nothing():
    track, matched, beside, chance = _sea(0)
    unknown = pd.Series([None] * len(matched), dtype="boolean")
    assert unmatched_tracks(track, unknown, beside, chance) == []


@pytest.mark.parametrize("matched", [[True, False, False], [False]])
def test_a_failed_track_leaves_the_view_without_ais_also_where_nothing_was_seen(
    roots, monkeypatch, matched
):
    """Every look of the track goes, on all its days: an empty one would otherwise count as "no dark boats"."""
    looks, hit = _gfw_boats(roots, matched)
    seen_on = {}

    def fail_its_track(track, *_):
        seen_on["track"] = track[0]
        return [track[0]]

    monkeypatch.setattr(module, "unmatched_tracks", fail_its_track)
    again, dets = with_detections(Split(cutoff=START + pd.Timedelta(days=720).to_pytimedelta()))
    blank = again["y_no_ais"].isna()
    assert again["y"].tolist() == looks["y"].tolist()  # every boat still counts in the full view
    assert blank[hit].all() and 20 < blank.sum() < len(again)
    days = pd.to_datetime(again.loc[blank, "date"])
    assert (np.diff(days) / pd.Timedelta(days=12) % 1 == 0).all()  # one track: every 12th day
    assert dets["matched"].isna().all()


def test_a_track_odd_only_beside_ships_is_kept():
    """12 of 15 boats beside a ship unmatched, but the track's share overall is as everywhere: too little to drop it."""
    rng = np.random.default_rng(0)
    track = np.repeat([f"t{k}" for k in range(20)], 200)
    beside, dark = rng.random(4000) < 0.4, rng.random(4000) < 0.3
    first = np.flatnonzero(track == "t0")
    beside[first], dark[first] = False, np.arange(200) < 48
    beside[first[-15:]], dark[first[-12:]] = True, True  # 60 of 200 dark: 30%
    assert unmatched_tracks(track, ~dark, beside, 0.05) == []

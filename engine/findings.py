"""Layer 7's input: every place in exactly one category (engine/places, #611), and every flag in plain words
(engine/findings, #598). Both only read what the other stages found; nothing here decides what is unusual.

A flag says "more boats than expected, worth checking". It never says why they were there, and names no vessel.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from core.crs import to_wgs84
from core.grid import FINE
from engine import sky

CATEGORIES = ("unnamed_pattern", "odd_day", "not_enough_looks", "named_pattern", "quiet")
_WHAT = {
    "excess": "The whole area holds more boats than its cargo traffic and the average of the sea explain",
    "cluster": "One spot is busier than the rest of its area",
    "burst": "One stretch of days was busier than usual for this area",
    "spell": "One spot was busier than usual for one stretch of days",
    "recurrence": "Boats come back on a regular beat",
}


def _members(row, regions: pd.Series) -> list[str]:
    """Cells a flagged test is about: the spot's own, else the whole region."""
    if isinstance(row.cells, str):
        return row.cells.split()
    return list(regions.index[regions == row.region_id])


def _one_in(chance: float) -> str:
    return (
        "fewer than 1 test in 10,000" if chance < 1.5e-4 else f"about 1 test in {1 / chance:,.0f}"
    )


def _moon(row) -> str:
    """Which part of the moon's cycle a rhythm on the moon's clock falls in; its phase counts from a true new moon."""
    middle = (row.phase_days + row.window_days / 2) / sky.SYNODIC  # 0 new, 0.5 full, 1 new again
    if row.period_days < sky.SYNODIC / 1.5:  # half a lunation: new and full moon alike
        new_or_full = round(middle * 4) % 2 == 0
        return "around new and full moon" if new_or_full else "around the half moons"
    parts = "new moon", "first quarter", "full moon", "last quarter"
    return f"around {parts[round(middle * 4) % 4]}"


def _in_window(row, date: pd.Series) -> pd.Series:
    """Which dates lie in the stretch a burst test found."""
    start = pd.Timestamp(row.start_date)
    day = pd.to_datetime(date)
    return (day >= start) & (day < start + pd.Timedelta(days=row.window_days))


def places(
    evidence: pd.DataFrame, maps: pd.DataFrame, looks: pd.DataFrame, regions: pd.Series
) -> pd.DataFrame:
    """engine/places rows: per view and cell its one category over the whole period, the first of these that fits.

    unnamed_pattern: in a flagged cluster, or in a region flagged for excess or a rhythm. However regular, it stays
        unnamed until a known layer explains it: repeating never makes a pattern innocent.
    odd_day: a boat was seen there during its region's flagged burst, or a flagged spell at that spot.
    not_enough_looks: too few looks to say anything (maps' trusted). Worth an image, never a patrol.
    named_pattern: a boat was seen, and the known layers and listed objects explain more of it than the residual.
    quiet: looked at often enough, and nothing stands out.
    Known-answer test: test_findings.py."""
    out = []
    for view, m in maps[maps["season"] == "all"].groupby("view"):
        m = m.set_index("cell_id")
        lk = looks
        if view == "no_ais":
            lk = looks.assign(y=looks["y_no_ais"].fillna(0.0))
        boats = lk.groupby("cell_id")["y"].sum().reindex(m.index, fill_value=0.0)
        pattern, odd = pd.Series(False, m.index), pd.Series(False, m.index)
        for row in evidence[(evidence["view"] == view) & evidence["flag"]].itertuples():
            cells = _members(row, regions)
            if row.kind in ("burst", "spell"):
                hit = lk[lk["cell_id"].isin(cells) & (lk["y"] > 0)]
                odd[hit.loc[_in_window(row, hit["date"]), "cell_id"].unique()] = True
            else:
                pattern[cells] = True
        named = (boats > 0) & (m["known_rate"].fillna(0.0) > m["residual_rate"])
        category = np.select(
            [pattern, odd, ~m["trusted"], named], list(CATEGORIES[:4]), default="quiet"
        )
        out.append(pd.DataFrame({"view": view, "cell_id": m.index, "category": category, "boats": boats.to_numpy()}))  # fmt: skip
    return pd.concat(out, ignore_index=True)


def explain(
    evidence: pd.DataFrame,
    sightings: pd.DataFrame,
    looks: pd.DataFrame,
    regions: pd.Series,
    rate: float,
    cargo: Sequence[str] = ("ais_hours",),
) -> pd.DataFrame:
    """engine/findings rows: one per flagged test, strongest first, with a summary an officer can read. rate: the share
    of tests that chance alone flags (evidence.chance_rate). cargo: the looks columns that add up to
    the cargo hours. Known-answer test: test_findings.py."""
    known = sightings["matched"].notna().any()
    dark = sightings["matched"].eq(False).fillna(False).astype(bool)
    sightings = sightings.assign(dark=dark.to_numpy())
    rows = []
    row: Any  # a named tuple; pandas types its fields as anything a cell can hold
    for row in evidence[evidence["flag"]].itertuples():
        cells = _members(row, regions)
        lk = looks[looks["cell_id"].isin(cells)]
        seen = sightings[sightings["cell_id"].isin(cells)]
        counted = seen[seen["dark"]] if row.view == "no_ais" else seen
        when = f"on {lk['date'].nunique()} days with a radar pass"
        if row.kind in ("burst", "spell"):
            inside = _in_window(row, counted["date"])
            first = pd.Timestamp(row.start_date)
            last = first + pd.Timedelta(days=row.window_days - 1)
            when = f"from {_day(first)} to {_day(last)}" if last > first else f"on {_day(first)}"
            before, counted = len(counted), counted[inside.to_numpy()]
            when += f", of {before} in the whole period"
        # where the counted boats are, not the middle of the cells: a region can bend around a headland
        lon, lat = to_wgs84(np.array([counted["x_m"].mean()]), np.array([counted["y_m"].mean()]))
        days = pd.to_datetime(counted["date"]).value_counts()
        boats = "boat" if len(counted) == 1 else "boats"
        kind = f"{boats} without AIS" if row.view == "no_ais" else boats
        text = [f"{_WHAT[row.kind]}: {len(counted)} {kind} {when}."]
        if row.kind == "recurrence":
            text.append(f"Every {row.period_days:g} days, seen in {row.cycles:.0f} cycles.")
            if sky.lunar(row.period_days):
                text.append(f"That keeps time with the moon, not the calendar: {_moon(row)}.")
            if row.cycles <= 2:
                text.append("Two cycles are weak evidence.")
        if row.view == "all" and known:
            without = int(counted["dark"].sum())
            text.append(f"{without} of them {'was' if without == 1 else 'were'} not on AIS.")
        if len(days) > 1:
            most = f"at most {days.iloc[0]} on one ({_day(days.index[0])})"
            text.append(
                f"Seen on {len(days)} separate days, {most if days.iloc[0] > 1 else 'one at a time'}."
            )
        hours = lk[list(cargo)].to_numpy().sum()
        text.append(f"Cargo ship hours there on those days: {hours:,.0f}.")
        text.append(
            f"The score is {row.llr / row.threshold:.1f} times the bar, which chance alone passes in 1 test in "
            f"{1 / rate:,.0f}. Chance alone gets as far as this place in {_one_in(row.chance)}."
        )
        text.append("Unusual, worth checking. This says nothing about what the boats were doing.")
        rows.append(
            {
                "view": row.view,
                "region_id": row.region_id,
                "kind": row.kind,
                "lon": float(lon[0]),
                "lat": float(lat[0]),
                "km2": len(cells) * (FINE / 1000) ** 2,
                "boats": len(counted),
                "times_bar": row.llr / row.threshold,
                "chance": row.chance,
                "text": " ".join(text),
            }
        )  # fmt: skip
    columns = [
        "view",
        "region_id",
        "kind",
        "lon",
        "lat",
        "km2",
        "boats",
        "times_bar",
        "chance",
        "text",
    ]
    return pd.DataFrame(rows, columns=columns).sort_values(
        "times_bar", ascending=False, ignore_index=True
    )


def _day(day: pd.Timestamp) -> str:
    return f"{day.day} {day:%B %Y}"

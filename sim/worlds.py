"""Planted worlds with a known answer for engine v2's known-answer tests (docs/specs/engine.md, "Testing").

Each world returns looks in the engine/looks shape (cell_id, date, exposure, p_detect, y, ais_hours) plus
the truth it planted. Looks are sparse (a pass every 6-12 days per cell), many are empty, and p_detect varies.
The rates and sizes below only shape the test worlds; nothing in the engine reads them.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from shapely import contains_xy
from shapely.affinity import rotate
from shapely.geometry import box

START = date(2025, 1, 1)
CELL_M = 2000


@dataclass(frozen=True)
class World:
    cells: pd.DataFrame  # cell_id, x_m, y_m
    looks: pd.DataFrame  # engine/looks rows
    truth: dict[str, Any] = field(default_factory=dict)


def _grid(nx: int, ny: int) -> pd.DataFrame:
    x, y = (a.ravel() * CELL_M for a in np.meshgrid(np.arange(nx), np.arange(ny)))
    ids = [
        f"{CELL_M}_{a // CELL_M}_{b // CELL_M}" for a, b in zip(x, y, strict=True)
    ]  # as core.grid
    return pd.DataFrame({"cell_id": ids, "x_m": x, "y_m": y})


def _passes(rng: np.random.Generator, cells: pd.DataFrame, n_days: int) -> pd.DataFrame:
    """Looks without y or ais_hours, plus `day` (days since START) and `cell` (row in cells)."""
    n = n_days // 6 + 2
    gaps = rng.integers(6, 13, (len(cells), n))
    gaps[:, 0] = rng.integers(0, 12, len(cells))  # each cell starts at its own point in the cycle
    day = gaps.cumsum(axis=1)
    cell, k = np.nonzero(day < n_days)
    wind = rng.gamma(
        2.0, 3.0, len(cell)
    )  # m/s, as in the toys (docs/specs/engine.md, "Toy evidence")
    return pd.DataFrame(
        {
            "cell_id": cells["cell_id"].to_numpy()[cell],
            "date": (pd.Timestamp(START) + pd.to_timedelta(day[cell, k], unit="D")).date,
            "exposure": rng.uniform(0.3, 1.0, len(cell)),
            "p_detect": 1 / (1 + np.exp(0.5 * wind - 2.0)),
            "day": day[cell, k],
            "cell": cell,
        }
    )


def _look(rng: np.random.Generator, passes: pd.DataFrame, activity, ais_hours) -> pd.DataFrame:
    """engine/looks rows: detections thinned from `activity` (one value per pass) by exposure x p_detect."""
    mu = activity * passes["exposure"] * passes["p_detect"]
    looks = passes.drop(columns=["day", "cell"])
    return looks.assign(y=rng.poisson(mu).astype(float), ais_hours=ais_hours)


def constant_rate(seed: int, *, n_cells: int, n_days: int, rate: float) -> World:
    """Every cell has the same true activity `rate`; exposure and p_detect vary per look (some p_detect < 0.1).
    truth: {"rate": rate}."""
    rng = np.random.default_rng(seed)
    cells = _grid(n_cells, 1)
    return World(cells, _look(rng, _passes(rng, cells, n_days), rate, 0.0), {"rate": rate})


def planted_regions(seed: int, *, n_regions: int, side: int) -> World:
    """A side x side grid split into n_regions connected blocks, each with its own AIS hours and detection rate.
    truth: {"region_id": pd.Series indexed by cell_id}."""
    rng = np.random.default_rng(seed)
    cells = _grid(side, side)
    # blocks: vertical bands, each cut into near-equal rows; a rectangle is always connected
    bands = np.array_split(np.arange(n_regions), int(np.sqrt(n_regions)))
    col, row = cells["x_m"].to_numpy() // CELL_M, cells["y_m"].to_numpy() // CELL_M
    band = col * len(bands) // side
    region = np.array([bands[b][r * len(bands[b]) // side] for b, r in zip(band, row, strict=True)])
    level = rng.permutation(n_regions)  # evenly spaced levels, so no two regions look alike
    passes = _passes(rng, cells, 180)
    mine = level[region[passes["cell"]]]
    hours = 4.0 * mine * rng.gamma(10.0, 0.1, len(passes))
    truth = pd.Series([f"r{i}" for i in region], index=cells["cell_id"], name="region_id")
    return World(cells, _look(rng, passes, 0.1 + 0.4 * mine, hours), {"region_id": truth})


def known_plus_residual(seed: int, *, n_days: int, beta: float, hotspot_rate: float) -> World:
    """A busy AIS ground (detections = beta x ais_hours) with a residual hotspot in the region right beside it,
    and quiet regions with no residual. truth: {"beta": beta, "residual": pd.Series rate per region_id,
    "regions": pd.Series region_id per cell_id}."""
    rng = np.random.default_rng(seed)
    cells = _grid(
        12, 4
    )  # four 3 x 4 blocks, left to right; AIS spills from the ground into the hotspot
    names = np.array(["ground", "hotspot", "quiet_a", "quiet_b"])
    mean_hours = np.array([20.0, 4.0, 0.5, 0.5])
    block = cells["x_m"].to_numpy() // CELL_M // 3
    passes = _passes(rng, cells, n_days)
    mine = block[passes["cell"]]
    hours = mean_hours[mine] * rng.gamma(2.0, 0.5, len(passes))
    residual = pd.Series([0.0, hotspot_rate, 0.0, 0.0], index=names)
    looks = _look(rng, passes, beta * hours + residual.to_numpy()[mine], hours)
    regions = pd.Series(names[block], index=cells["cell_id"], name="region_id")
    return World(cells, looks, {"beta": beta, "residual": residual, "regions": regions})


def two_known_layers(seed: int, *, n_days: int, betas: dict[str, float], hotspot: float) -> World:
    """A cargo ground and a fishing ground with a residual hotspot between them, and a quiet region. Both layers'
    hours spill into the hotspot and into each other's ground. betas: detections per ais_hours and per fishing_hours.
    truth: {"residual": pd.Series rate per region_id, "regions": pd.Series region_id per cell_id}."""
    rng = np.random.default_rng(seed)
    cells = _grid(12, 4)  # four 3 x 4 blocks, left to right
    names = np.array(["cargo", "hotspot", "fishing", "quiet"])
    block = cells["x_m"].to_numpy() // CELL_M // 3
    passes = _passes(rng, cells, n_days)
    mine = block[passes["cell"]]
    mean_hours = {"ais_hours": [20.0, 4.0, 2.0, 0.5], "fishing_hours": [2.0, 4.0, 10.0, 0.5]}
    hours = {k: np.array(m)[mine] * rng.gamma(2.0, 0.5, len(mine)) for k, m in mean_hours.items()}
    residual = pd.Series([0.0, hotspot, 0.0, 0.0], index=names)
    activity = residual.to_numpy()[mine] + sum(betas[k] * h for k, h in hours.items())
    looks = _look(rng, passes, activity, hours["ais_hours"])
    looks["fishing_hours"] = hours["fishing_hours"]
    regions = pd.Series(names[block], index=cells["cell_id"], name="region_id")
    return World(cells, looks, {"residual": residual, "regions": regions})


def recurring_burst(
    seed: int, *, n_regions: int, n_days: int, extra: float, period_days: float | None
) -> World:
    """n_regions regions with a normal rate; if period_days is set, one region gets +extra activity for a random
    2-5 day window every period_days (random phase). period_days=None is the null world.
    truth: {"region": planted region_id or None, "period_days", "phase_days", "length_days",
    "mu": expected detections per look without the burst, "regions": pd.Series region_id per cell_id}."""
    rng = np.random.default_rng(seed)
    cells = _grid(n_regions, 1)  # one cell per region
    names = np.array([f"r{i}" for i in range(n_regions)])
    normal = rng.lognormal(np.log(2.0), 0.6, n_regions)  # about 2 boats a day, as in the toys
    passes = _passes(rng, cells, n_days)
    cell, day = passes["cell"].to_numpy(), passes["day"].to_numpy()
    activity = normal[cell]
    mu = activity * passes["exposure"] * passes["p_detect"]
    truth: dict[str, Any] = dict.fromkeys(("region", "period_days", "phase_days", "length_days"))
    if period_days is not None:
        k, phase = rng.integers(n_regions), rng.uniform(0, period_days)
        length = rng.uniform(2, 5)
        on = (cell == k) & ((day - phase) % period_days < length)
        activity = activity + extra * on
        truth = {
            "region": str(names[k]),
            "period_days": period_days,
            "phase_days": phase,
            "length_days": length,
        }
    regions = pd.Series(names, index=cells["cell_id"], name="region_id")
    return World(cells, _look(rng, passes, activity, 0.0), truth | {"mu": mu, "regions": regions})


def small_hotspot(seed: int, *, side: int, n_days: int, normal: float, extra: float) -> World:
    """One side x side region at a constant `normal` rate, with `extra` more in 3 cells next to each other, away from
    the edge. truth: {"hot": their cell_ids, "mu": expected detections per look without the hotspot}."""
    rng = np.random.default_rng(seed)
    cells = _grid(side, side)
    col, row = rng.integers(1, side - 1, 2)
    hot = [row * side + col, row * side + col + 1, (row + 1) * side + col]
    passes = _passes(rng, cells, n_days)
    mu = normal * passes["exposure"] * passes["p_detect"]
    looks = _look(rng, passes, normal + extra * passes["cell"].isin(hot), 0.0)
    return World(cells, looks, {"hot": set(cells["cell_id"].iloc[hot]), "mu": mu})


def listed_object(
    seed: int,
    *,
    side: int,
    n_days: int,
    normal: float,
    object_rate: float,
    extra: float,
    where: str,
) -> World:
    """One side x side region at a constant `normal` rate with a fixed object that radar sees at `object_rate`, and
    `extra` more boats away from the object in its own cell (where="same") or the one beside it ("next").
    looks also hold y_fixed, the detections at the object. truth: {"object", "hot": their cell_ids}."""
    rng = np.random.default_rng(seed)
    cells = _grid(side, side)
    col, row = rng.integers(1, side - 1, 2)
    at = row * side + col
    hot = {"same": at, "next": at + 1}[where]
    passes = _passes(rng, cells, n_days)
    looks = _look(rng, passes, normal + extra * (passes["cell"] == hot), 0.0)
    still = _look(rng, passes, object_rate * (passes["cell"] == at), 0.0)["y"]
    looks = looks.assign(
        y=looks["y"] + still, y_fixed=still, ais_hours=rng.gamma(2.0, 0.5, len(looks))
    )
    ids = cells["cell_id"]
    return World(cells, looks, {"object": ids[at], "hot": ids[hot]})


def ais_and_dark(
    seed: int, *, side: int, n_days: int, with_ais: float, dark: float, extra: float
) -> World:
    """A sea of AIS traffic (`with_ais` boats a look) that a few boats without AIS cross at random (`dark`), with
    `extra` more without AIS in 3 cells next to each other. looks also hold y_no_ais.
    truth: {"hot": the 3 cell_ids}."""
    rng = np.random.default_rng(seed)
    cells = _grid(side, side)
    col, row = rng.integers(1, side - 1, 2)
    hot = [row * side + col, row * side + col + 1, (row + 1) * side + col]
    passes = _passes(rng, cells, n_days)
    hours = rng.gamma(0.5, 2.0, len(cells))[passes["cell"]] * rng.gamma(2.0, 0.5, len(passes))
    seen = _look(rng, passes, with_ais, hours)
    no_ais = _look(rng, passes, dark + extra * passes["cell"].isin(hot), hours)["y"]
    looks = seen.assign(y=seen["y"] + no_ais, y_no_ais=no_ais)
    return World(cells, looks, {"hot": set(cells["cell_id"].iloc[hot])})


def orbit(seed: int, *, n_days: int, shift_day: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Boats seen by a satellite on known tracks, as GFW reports them: (detections, passes).

    detections: x_m, y_m, time_utc (whole hours) over a 1000 x 1000 km sea with crowded and empty parts, and nothing
    at all within 60 km of the origin. passes: date, hour, footprint, for passes that took place (1 in 10 did not).
    Each of 6 tracks repeats every 12 days; from shift_day on every track lies 145 km further west, as in June 2026.
    """
    rng = np.random.default_rng(seed)
    half, swath = 500e3, 250e3
    sea = box(-half, -half, half, half)
    crowd = rng.uniform(-half, half, (12, 2))
    dets, rows = [], []
    for k, day0 in enumerate(rng.choice(12, 6, replace=False)):
        hour, tilt = (
            (6, -10.0) if k % 2 else (18, 10.0)
        )  # descending in the morning, ascending in the evening
        centre = rng.uniform(-200e3, 200e3)
        for day in range(int(day0), n_days, 12):
            x = centre - (145e3 if day >= shift_day else 0.0)
            strip = rotate(box(x - swath / 2, -2 * half, x + swath / 2, 2 * half), tilt, (x, 0))
            footprint = strip.intersection(sea)
            if rng.random() < 0.1:
                continue
            xy = np.r_[
                rng.uniform(-half, half, (300, 2)),
                crowd[rng.integers(12, size=300)] + rng.normal(0, 30e3, (300, 2)),
            ]
            xy = xy[contains_xy(footprint, xy) & (np.hypot(*xy.T) > 60e3)]
            time = pd.Timestamp(START, tz="UTC") + pd.Timedelta(days=day, hours=hour)
            dets.append(pd.DataFrame({"x_m": xy[:, 0], "y_m": xy[:, 1], "time_utc": time}))
            rows.append((time.date(), hour, footprint))
    return pd.concat(dets, ignore_index=True), pd.DataFrame(
        rows, columns=["date", "hour", "footprint"]
    )


def lane_and_anchorage(
    seed: int, *, n_days: int, shift_cells: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """AIS presence (reference/presence_2km rows) for a diagonal lane under way and an anchorage of stopped ships, over
    a thin scatter of both. The anchorage moves shift_cells east halfway through the days.
    truth: {"lane": cell_ids, "anchorage": (cell_ids first half, cell_ids second half)}."""
    rng = np.random.default_rng(seed)
    cells = _grid(30, 20)
    x, y = cells["x_m"].to_numpy() // CELL_M, cells["y_m"].to_numpy() // CELL_M
    ids = cells["cell_id"].to_numpy()
    off = np.abs(x - y)
    lane = np.select([off == 0, off == 1], [2.0, 1.0], 0.0)  # busiest along the middle
    early, late = ((x >= a) & (x < a + 4) & (y >= 3) & (y < 6) for a in (16, 16 + shift_cells))
    rows = []
    for day in range(n_days):
        for speed_bin, hours in (
            ("10-15", lane),
            ("<2", 10.0 * (late if day >= n_days / 2 else early)),
        ):
            seen = hours * rng.gamma(2.0, 0.5, len(cells)) + 0.5 * (rng.random(len(cells)) < 0.01)
            rows.append(
                pd.DataFrame(
                    {
                        "cell_id": ids,
                        "date": START + pd.Timedelta(days=day),
                        "vessel_type": "cargo",
                        "speed_bin": speed_bin,
                        "hours": seen,
                    }
                )
            )
    presence = pd.concat(rows, ignore_index=True)
    truth = {"lane": set(ids[lane > 0]), "anchorage": (set(ids[early]), set(ids[late]))}
    return presence[presence["hours"] > 0].reset_index(drop=True), truth

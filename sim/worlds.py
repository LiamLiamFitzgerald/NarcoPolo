"""Planted worlds with a known answer for engine v2's known-answer tests (docs/specs/engine.md, "Testing").

Each world returns looks in the engine/looks shape (cell_id, date, exposure, p_detect, y, ais_hours) plus
the truth it planted. Looks are sparse (a pass every few days per cell), many are empty, and p_detect varies.
"""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class World:
    cells: pd.DataFrame  # cell_id, x_m, y_m
    looks: pd.DataFrame  # engine/looks rows
    truth: dict[str, Any] = field(default_factory=dict)


def constant_rate(seed: int, *, n_cells: int, n_days: int, rate: float) -> World:
    """Every cell has the same true activity `rate`; exposure and p_detect vary per look (some p_detect < 0.1).
    truth: {"rate": rate}."""
    raise NotImplementedError("worlds.constant_rate (#481 fill issue: simulator worlds)")


def planted_regions(seed: int, *, n_regions: int, side: int) -> World:
    """A side x side grid split into n_regions connected blocks, each with its own AIS hours and detection rate.
    truth: {"region_id": pd.Series indexed by cell_id}."""
    raise NotImplementedError("worlds.planted_regions (#481 fill issue: simulator worlds)")


def known_plus_residual(seed: int, *, n_days: int, beta: float, hotspot_rate: float) -> World:
    """A busy AIS ground (detections = beta x ais_hours) with a residual hotspot in the region right beside it,
    and quiet regions with no residual. truth: {"beta": beta, "residual": pd.Series rate per region_id,
    "regions": pd.Series region_id per cell_id}."""
    raise NotImplementedError("worlds.known_plus_residual (#481 fill issue: simulator worlds)")


def recurring_burst(
    seed: int, *, n_regions: int, n_days: int, extra: float, period_days: float | None
) -> World:
    """n_regions regions with a normal rate; if period_days is set, one region gets +extra activity for a random
    2-5 day window every period_days (random phase). period_days=None is the null world.
    truth: {"region": planted region_id or None, "period_days", "phase_days", "length_days",
    "mu": expected detections per look without the burst, "regions": pd.Series region_id per cell_id}."""
    raise NotImplementedError("worlds.recurring_burst (#481 fill issue: simulator worlds)")

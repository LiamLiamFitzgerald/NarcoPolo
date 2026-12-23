"""Engine v2, minimum version: known behaviours + residual (docs/specs/engine.md, #481).

Expected detections in a look = (known layers + residual) x exposure x p_detect. Known layers are learned from
AIS-labelled boats; the residual starts from one prior that is the same everywhere. Every stage passes on a
likelihood or a probability, never a rank.

Stages: looks -> regions -> layers (joint fit) -> sightings + maps + evidence. `python -m engine` runs them on everything up to the
snapshot date.
"""

import logging

import numpy as np
import pandas as pd

from core import io
from core.config import Config, load
from core.grid import centroid
from core.split import Split
from engine import evidence, layers, looks, maps, regions, sightings

log = logging.getLogger(__name__)


def run(split: Split) -> None:
    """Build every engine/ stage file from the days before split.cutoff."""
    cfg, _ = load(io.CONFIG_PATH)
    e = cfg["engine"]
    if unset := sorted(k for k, v in e.items() if v is None):
        raise ValueError(f"config engine keys not decided yet: {', '.join(unset)}")
    provenance = io.read_provenance("reference/presence_2km")

    lk, dets = looks.with_detections(split)
    io.write_stage("engine/looks", lk, provenance)
    region, model, found = judge(lk, split, cfg)
    log.info("known layers: %s detections per unit", model.beta)
    for group in model.tied:
        log.warning(
            "known layers %s cannot be told apart: only their sum means anything", " + ".join(group)
        )
    mu = layers.expected(model, lk, region)
    seen = sightings.build(dets, lk, region, mu)
    io.write_stage("engine/sightings", seen, provenance)
    at = pd.Series(range(len(region)), index=region.index)
    lit = lk["exposure"] * lk["p_detect"]
    shape, mean = layers.learn_prior(
        lk["cell_id"].map(at), lk["y"], layers.known_rate(model, lk), lit, len(at)
    )
    log.info("residual prior per cell: mean %.2g, shape %.2g", mean, shape)
    grid = maps.build(model, lk, region, e["min_looks_trusted"], cfg["interval"], mean, shape)
    io.write_stage("engine/regions", region.reset_index(), provenance)
    io.write_stage("engine/maps", grid, provenance)
    io.write_stage("engine/evidence", found, provenance)
    log.info("%d of %d tests are unusual: worth checking", found["flag"].sum(), len(found))


def judge(
    lk: pd.DataFrame, split: Split, cfg: Config
) -> tuple[pd.Series, layers.Fit, pd.DataFrame]:
    """Regions, fit and evidence for a looks table: every step that can raise a false flag, so the noise test
    (validate/noise.py) runs the same chain as the engine."""
    e = cfg["engine"]
    region = _regions(lk, e["n_regions"], cfg["seed"])
    model = layers.fit(
        lk, region, split, cfg["interval"], e["residual_prior_rate"], list(e["known_layers"])
    )
    found = evidence.table(
        lk,
        region,
        layers.expected(model, lk, region),
        e["periods_days"],
        e["fold_windows_days"],
        e["false_alarms_per_region_year"],
        e["null_shuffles"],
        np.random.default_rng(cfg["seed"]),
    )
    return region, model, found


def _regions(lk: pd.DataFrame, n_regions: int, seed: int) -> pd.Series:
    """region_id per looked cell, from its AIS hours alone. Never from its detections: regions drawn around the same
    detections they are then tested on raise false alarms from pure noise (6.5 of 40 regions, against 0.3 wanted).
    Percentiles, because real hours are so skewed that raw values put each busy cell in a region of its own."""
    per_cell = lk.groupby("cell_id")[["ais_hours"]].mean().rank(pct=True)
    xy = np.array([centroid(c) for c in per_cell.index])
    cells = pd.DataFrame({"cell_id": per_cell.index, "x_m": xy[:, 0], "y_m": xy[:, 1]})
    return regions.cluster(cells, per_cell.reset_index(), n_regions, seed)

"""Engine v2, minimum version: known behaviours + residual (docs/specs/engine.md, #481).

Expected detections in a look = (known layers + residual) x exposure x p_detect. Known layers are learned from
AIS-labelled boats; the residual starts from one prior that is the same everywhere. Every stage passes on a
likelihood or a probability, never a rank.

Stages: looks -> regions -> layers (joint fit) -> sightings + maps + evidence + forecast -> findings (flags in
words, every place in one category). `python -m engine` runs them on everything up to the
snapshot date.
"""

import logging
from collections.abc import Mapping

import numpy as np
import pandas as pd

from core import io
from core.config import Config, load
from core.grid import centroid
from core.split import Split
from engine import evidence, findings, forecast, layers, looks, maps, regions, sightings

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
    region, models, found = judge(lk, split, cfg)
    at = pd.Series(range(len(region)), index=region.index)
    grids = []
    for view, seen in looks.views(lk).items():
        model = models[view]
        log.info("%s, known layers: %s detections per unit", view, model.beta)
        for group in model.tied:
            log.warning(
                "%s: known layers %s cannot be told apart: only their sum means anything",
                view,
                " + ".join(group),
            )
        wave = layers.season(model, seen)
        lit = seen["exposure"] * seen["p_detect"] * wave
        shape, mean = layers.learn_prior(
            seen["cell_id"].map(at), seen["y"], layers.known_rate(model, seen) / wave, lit, len(at)
        )
        log.info("%s, residual prior per cell: mean %.2g, shape %.2g", view, mean, shape)
        log.info("%s, season: %.2f to %.2f times the usual", view, wave.min(), wave.max())
        grids.append(
            maps.build(
                model, seen, region, e["min_looks_trusted"], cfg["interval"], mean, shape, view
            )
        )
    grid = pd.concat(grids, ignore_index=True)
    # one row per boat, so one expectation: the full view's
    record = sightings.build(dets, lk, region, layers.expected(models["all"], lk, region))
    io.write_stage("engine/sightings", record, provenance)
    io.write_stage("engine/regions", region.reset_index(), provenance)
    io.write_stage("engine/maps", grid, provenance)
    io.write_stage("engine/evidence", found, provenance)
    next_week = forecast.ahead(lk, region, models, split, cfg["interval"], e["forecast_days"])
    io.write_stage("engine/forecast", next_week, provenance)
    share = e["false_alarms_per_region_year"] / found["view"].nunique()
    # a layer averaged over neighbouring cells holds the same ships again
    here = [k for k, v in e["known_layers"].items() if not (isinstance(v, Mapping) and v["around"])]
    said = findings.explain(found, record, lk, region, evidence.chance_rate(lk, share), here)
    io.write_stage("engine/findings", said, provenance)
    io.write_stage("engine/places", findings.places(found, grid, lk, region), provenance)
    for line in said.itertuples():
        log.info("%.2fN %.2fE: %s", line.lat, line.lon, line.text)
    for view, rows in found.groupby("view"):
        log.info("%s: %d of %d tests unusual: worth checking", view, rows["flag"].sum(), len(rows))


def judge(
    lk: pd.DataFrame, split: Split, cfg: Config
) -> tuple[pd.Series, dict[str, layers.Fit], pd.DataFrame]:
    """Regions, fit per view and evidence for a looks table: every step that can raise a false flag, so the noise test
    (validate/noise.py) runs the same chain as the engine.

    Each view (looks.views, #582) has its own fit, sea average, clumpiness and nulls, on the same regions. All tests of
    all views share one yearly budget, so a second view adds no false flags."""
    e = cfg["engine"]
    region = _regions(lk, e["n_regions"], cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    views, models, found = looks.views(lk), {}, []
    for view, seen in views.items():
        models[view] = layers.fit(
            seen, region, split, cfg["interval"], e["residual_prior_rate"], list(e["known_layers"])
        )
        found.append(
            evidence.table(
                seen,
                region,
                layers.expected(models[view], seen, region),
                e["periods_days"],
                e["fold_windows_days"],
                e["false_alarms_per_region_year"] / len(views),
                e["null_shuffles"],
                rng,
                e["same_day_reach_km"],
                view,
                e["null_finer"],
                layers.season(models[view], seen),
                e["new_moon_days"],
            )
        )
    return region, models, pd.concat(found, ignore_index=True)


def _regions(lk: pd.DataFrame, n_regions: int, seed: int) -> pd.Series:
    """region_id per looked cell: compact blocks of neighbouring cells, from their position alone (#595). Never from the
    detections: regions drawn around the same detections they are then tested on raise false alarms from pure noise
    (6.5 of 40 regions, against 0.3 wanted). Nor from AIS hours: that made one region of 638 cells, too large for a
    few boats to stand out in, and a quarter of the regions had 4 or fewer."""
    ids = np.unique(lk["cell_id"])
    xy = np.array([centroid(c) for c in ids])
    cells = pd.DataFrame({"cell_id": ids, "x_m": xy[:, 0], "y_m": xy[:, 1]})
    return regions.cluster(cells, cells, n_regions, seed)

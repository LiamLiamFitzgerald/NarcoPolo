"""The looks table (engine/looks): one row per cell and day that a radar pass covered in usable conditions.

Columns: cell_id, date, exposure (covered sea share of calm passes, summed over the day), p_detect (the fitted curve in
reports/detect_prob.json averaged over the length mix), y (radar detections that day, every size, matched to AIS or
not), ais_hours (AIS vessel-hours in the cell that day, the known layer's label). Cell-days with no usable pass have
no row (Design principle 4).
"""

import json
import logging
import os
from datetime import date
from pathlib import Path

import pandas as pd

from core import io
from core.config import load
from core.detect_prob import mean_p
from core.grid import FINE, cell_ids
from core.split import Split

log = logging.getLogger(__name__)
_DAY = ["cell_id", "date"]


def build(split: Split) -> pd.DataFrame:
    """Read coverage/exposure, detect/detections, reference/presence_2km and reports/detect_prob.json; return
    engine/looks rows before the cutoff.

    Raises if an input is missing, the length mix is null (#365), or the curve was fitted on data from after the
    cutoff; never returns an empty frame that looks real. Known-answer test: test_looks.py.
    """
    cfg, _ = load(io.CONFIG_PATH)
    passes = io.read_stage("coverage/exposure")
    dets = io.read_stage("detect/detections")
    presence = io.read_stage("reference/presence_2km")
    presence = presence.assign(date=pd.to_datetime(presence["date"]).dt.date)
    curve = json.loads(
        (
            Path(os.environ.get("NARCO_REPORTS", io.ROOT / "reports")) / "detect_prob.json"
        ).read_text()
    )
    mix = cfg["detect_prob"]
    if mix["length_weights"] is None:
        raise ValueError(
            "config detect_prob.length_weights is null: no boat-length mix is sourced yet (#365)"
        )
    if date.fromisoformat(curve["cutoff"]) > split.cutoff:
        raise ValueError(
            f"detection curve fitted up to {curve['cutoff']}, past {split.cutoff}: look-ahead"
        )

    passes = passes.assign(date=passes["time_utc"].dt.date)
    passes = split.train(passes[passes["calm"] & (passes["exposure_small"] > 0)])
    lo, hi = presence["date"].min(), presence["date"].max()
    known = passes["date"].between(lo, hi)
    if not known.all():
        log.warning(
            "%d cell passes fall outside the AIS data (%s to %s); dropped", (~known).sum(), lo, hi
        )
        passes = passes[known]
    if passes.empty:
        raise ValueError(f"no usable radar pass before {split.cutoff} with AIS data ({lo} to {hi})")

    p = mean_p(curve, passes["wind_ms"], mix["length_bins_m"], mix["length_weights"])
    passes = passes.assign(seen=passes["exposure_small"] * p)
    looks = passes.groupby(_DAY, as_index=False)[["exposure_small", "seen"]].sum()

    dets = dets[~dets["ghost"]]
    dets = dets.assign(cell_id=cell_ids(dets["x_m"].to_numpy(), dets["y_m"].to_numpy(), FINE))
    y = dets.merge(passes[["cell_id", "pass_id", "date"]], on=["cell_id", "pass_id"])
    if len(y) < len(dets):
        log.info("%d of %d detections are not in a usable look", len(dets) - len(y), len(dets))
    ships = presence[presence["vessel_type"].isin(cfg["p4"]["presence_vessel_types"])]
    for name, daily in {
        "y": y.groupby(_DAY)["p_boat"].sum(),
        "ais_hours": ships.groupby(_DAY)["hours"].sum(),
    }.items():
        looks = looks.join(daily.rename(name), on=_DAY).fillna({name: 0.0})  # looked, none seen
    looks["p_detect"] = looks["seen"] / looks["exposure_small"]
    return looks.rename(columns={"exposure_small": "exposure"})[
        [*_DAY, "exposure", "p_detect", "y", "ais_hours"]
    ]

"""The looks table (engine/looks): one row per cell and day that a radar pass covered in usable conditions.

Two radar sources (config engine.radar_source), never mixed because they see different boats:
- "s1": our own Sentinel-1 processing (coverage/exposure, detect/detections); activity is in boats.
- "gfw": Global Fishing Watch's detections (raw/gfw_sar.parquet), looks recovered by engine.gfw; activity is in
  boats GFW can see, which leaves out most small ones.

Columns: cell_id, date, exposure (covered sea share of usable passes, summed over the day), p_detect (s1: the fitted
curve in reports/detect_prob.json averaged over the length mix; gfw: 1, by the unit above), y (radar detections that
day, every size, matched to AIS or not), y_fixed (those at a listed fixed object and without
an AIS match, #581), y_no_ais (all those without an AIS match, #582: empty where a boat's match is
unknown and on satellite tracks where the source's matching failed, no column where the source never says), then one column per known layer, named as in config
engine.known_layers: the AIS vessel-hours of its vessel types in the cell that day, or averaged over the cells around it. Cell-days with no usable pass have no row (Design
principle 4).
"""

import json
import logging
import os
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom
from shapely import contains_xy

from core import io
from core.config import Config, load
from core.crs import to_utm, to_wgs84
from core.detect_prob import mean_p
from core.grid import FINE, cell_ids, centroid
from core.split import Split
from engine import fixed, gfw
from engine.behaviours import speed_range

log = logging.getLogger(__name__)
_DAY = ["cell_id", "date"]
# one row per detection; weight is what it adds to y. A column its source does not have is empty.
_DET = [*_DAY, "time_utc", "x_m", "y_m", "weight", "length_m", "matched", "scene", "object"]


def build(split: Split) -> pd.DataFrame:
    """engine/looks rows before the cutoff, from the radar source in config and reference/presence_2km.

    Raises if an input is missing or nothing usable is left; never returns an empty frame that looks real.
    Known-answer tests: test_looks.py.
    """
    return with_detections(split)[0]


def with_detections(split: Split) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(build's looks, the detections counted in their y): `weight` summed per cell and day is y (#604)."""
    cfg, _ = load(io.CONFIG_PATH)
    source = cfg["engine"]["radar_source"]
    if source not in _SOURCES:
        raise ValueError(
            f"config engine.radar_source must be one of {sorted(_SOURCES)}, got {source!r}"
        )
    passes, dets = _SOURCES[source](
        cfg, split
    )  # cell_id, date, exposure, seen per cell and pass; _DET per detection inside one
    y = dets.groupby(_DAY)["weight"].sum()
    # a ship with AIS beside a buoy is the AIS layer's to explain
    still = dets["object"].notna() & ~dets["matched"].astype("boolean").fillna(False)
    y_fixed = dets[still].groupby(_DAY)["weight"].sum()

    presence = io.read_stage("reference/presence_2km")
    presence = presence.assign(date=pd.to_datetime(presence["date"]).dt.date)
    layers, dates = {}, []
    for name, spec in cfg["engine"]["known_layers"].items():
        rows, own = _layer(presence, spec, cfg["engine"]["stopped_below_kn"])
        if rows.empty:
            raise ValueError(f"reference/presence_2km has no rows for known layer {name}")
        layers[name] = rows
        dates.append((own.min(), own.max()))
    # days every layer has data for: outside a layer's own dates its hours are unknown, not 0
    lo, hi = max(a for a, _ in dates), min(b for _, b in dates)
    known = passes["date"].between(lo, hi)
    if not known.all():
        log.warning(
            "%d cell passes fall outside the AIS data (%s to %s); dropped", (~known).sum(), lo, hi
        )
        passes = passes[known]
    if passes.empty:
        raise ValueError(f"no usable radar pass before {split.cutoff} with AIS data ({lo} to {hi})")

    looks = passes.groupby(_DAY, as_index=False)[["exposure", "seen"]].sum()
    hours = {
        name: _hours(rows, cfg["engine"]["known_layers"][name]) for name, rows in layers.items()
    }
    for name, daily in {"y": y, "y_fixed": y_fixed, **hours}.items():
        looks = looks.join(daily.rename(name), on=_DAY).fillna({name: 0.0})  # looked, none seen
    looks["p_detect"] = looks["seen"] / looks["exposure"]
    dets = dets.merge(looks[_DAY])
    counts = ["y"]
    never_says = dets["matched"].isna().all()
    blank = np.zeros(len(looks), bool)
    if "track" in passes:  # gfw only
        beside = looks.set_index(_DAY)[list(layers)].sum(axis=1).gt(0)
        beside = beside.reindex(pd.MultiIndex.from_frame(dets[_DAY])).to_numpy()
        track = dets.assign(hour=dets["time_utc"].dt.hour).merge(
            passes.drop_duplicates([*_DAY, "hour"]), on=[*_DAY, "hour"], how="left"
        )["track"]
        chance = cfg["engine"]["unmatched_by_chance"]
        failed = unmatched_tracks(track.to_numpy(), dets["matched"], beside, chance)
        dets["matched"] = dets["matched"].astype("boolean").mask(track.isin(failed).to_numpy())
        # all their looks, empty cells too: leaving those in would say "looked, no dark boats"
        gone = passes.loc[passes["track"].isin(failed), _DAY].drop_duplicates()
        blank = pd.MultiIndex.from_frame(looks[_DAY]).isin(pd.MultiIndex.from_frame(gone))
        if failed:
            log.warning(
                "AIS matching seems to have failed on satellite tracks %s: %d of %d looks left out of the view without AIS",
                ", ".join(failed), blank.sum(), len(looks),
            )  # fmt: skip
    matched = dets["matched"].astype("boolean")
    if never_says:
        log.warning("%s has no AIS match flag: only the full view, no boats without AIS", source)
    else:
        if unknown := matched.isna().sum():
            log.warning(
                "%d detections do not say whether they match AIS: their looks are only in the full view",
                unknown,
            )
        weight = dets["weight"].mask(matched.fillna(False), 0.0).mask(matched.isna())
        no_ais = weight.groupby([dets[c] for c in _DAY]).sum(skipna=False)
        at = pd.MultiIndex.from_frame(looks[_DAY])
        looks["y_no_ais"] = no_ais.reindex(at, fill_value=0.0).to_numpy()
        looks.loc[blank, "y_no_ais"] = np.nan
        counts.append("y_no_ais")
    return looks[[*_DAY, "exposure", "p_detect", *counts, "y_fixed", *layers]], dets


def unmatched_tracks(track, matched, beside, by_chance: float) -> list[str]:
    """Satellite tracks on which the source failed to match ships to AIS (#676), so that its "no match" means nothing.
    Per detection, track: the satellite track that saw it; matched; beside: whether a ship of a known layer broadcast AIS in
    or next to its cell that day.

    A track failed if two shares are both higher than chance allows (by_chance over all tracks): its boats without a
    match, and those without one among its boats beside a broadcasting ship. The second keeps a track that crosses truly dark
    boats; the first one that only looks odd near ships. And most boats beside a ship must have no match: with thousands of
    boats a harmless difference passes chance too (#680). Known-answer test: test_unmatched_tracks.py."""
    m = pd.Series(np.asarray(matched), dtype="boolean")
    d = pd.DataFrame({"track": track, "dark": m.eq(False), "beside": beside})[m.notna()].dropna()
    failed = None
    for rows in (d, d[d["beside"].astype(bool)]):
        n = rows.groupby("track")["dark"].agg(["size", "sum"]).astype(int)
        if n.empty:
            return []
        chance = binom.sf(n["sum"] - 1, n["size"], n["sum"].sum() / n["size"].sum())
        odd = set(n.index[chance < by_chance / d["track"].nunique()])
        failed = odd if failed is None else failed & odd
    near = d[d["beside"].astype(bool)].groupby("track")["dark"].mean()
    return sorted(t for t in failed or [] if near[t] > 0.5)


def _layer(
    presence: pd.DataFrame, spec: Sequence | Mapping, stopped_below_kn: float
) -> tuple[pd.DataFrame, pd.Series]:
    """(presence rows of one known layer, the dates its vessel types have data for). spec: from config
    engine.known_layers, a list of vessel types (any speed, in the cell itself) or vessel_types, moving, around."""
    if not isinstance(spec, Mapping):
        rows = presence[presence["vessel_type"].isin(spec)]
        return rows, rows["date"]
    if set(spec) != {"vessel_types", "moving", "around"} or not isinstance(spec["moving"], bool):
        raise ValueError(
            f"a known layer needs vessel_types, moving (true or false) and around: {spec}"
        )
    rows = presence[presence["vessel_type"].isin(spec["vessel_types"])]
    moving = {}
    for label in rows["speed_bin"].unique():
        slow, fast = speed_range(label)
        if slow < stopped_below_kn < fast:
            raise ValueError(f"speed_bin {label!r} straddles engine.stopped_below_kn")
        moving[label] = slow >= stopped_below_kn
    return rows[rows["speed_bin"].map(moving).eq(spec["moving"])], rows["date"]


def _hours(rows: pd.DataFrame, spec: Sequence | Mapping) -> pd.Series:
    """A known layer's hours per cell and day; with `around`, the average over the sea cells that many cells each way,
    the cell itself included. Hours outside the sea cells of reference/cells are left out of it."""
    here = rows.groupby(_DAY)["hours"].sum()
    reach = spec["around"] if isinstance(spec, Mapping) else 0
    if not reach:
        return here
    cells = io.read_stage("reference/cells")
    sea = cells.loc[cells["level"] == FINE, "cell_id"]
    at = np.array([[int(v) for v in c.split("_")[1:]] for c in sea])
    steps = range(-reach, reach + 1)
    near = pd.concat(
        [
            pd.DataFrame({"from": sea.to_numpy(), "ix": at[:, 0] + a, "iy": at[:, 1] + b})
            for a in steps
            for b in steps
        ]
    )
    # each pair of a sea cell and a sea cell within reach
    near = near.merge(pd.DataFrame({"cell_id": sea.to_numpy(), "ix": at[:, 0], "iy": at[:, 1]}))
    size = near.groupby("cell_id").size()
    spread = here.reset_index().rename(columns={"cell_id": "from"}).merge(near, on="from")
    total = spread.groupby(_DAY)["hours"].sum()
    return total / size.reindex(total.index.get_level_values("cell_id")).to_numpy()


def views(looks: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The looks as each view counts them, in `y` (#582): "all" boats and, if the source says which, those with "no_ais"
    match. A look with a boat whose match is unknown is not in "no_ais". No view holds the other's count."""
    out = {"all": looks.drop(columns="y_no_ais", errors="ignore")}
    if "y_no_ais" in looks:
        out["no_ais"] = out["all"].assign(y=looks["y_no_ais"])[looks["y_no_ais"].notna()]
    return out


def _from_s1(cfg: Config, split: Split) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Our own passes. Raises while the length mix is null (#365), or if the curve was fitted past the cutoff."""
    passes = io.read_stage("coverage/exposure")
    dets = io.read_stage("detect/detections")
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
    p = mean_p(curve, passes["wind_ms"], mix["length_bins_m"], mix["length_weights"])
    passes = passes.assign(exposure=passes["exposure_small"], seen=passes["exposure_small"] * p)

    dets = dets[~dets["ghost"]]
    lon, lat = to_wgs84(dets["x_m"].to_numpy(), dets["y_m"].to_numpy())
    dets = dets.assign(
        cell_id=cell_ids(dets["x_m"].to_numpy(), dets["y_m"].to_numpy(), FINE),
        object=fixed.names_at(lon, lat, cfg),
    )[_in_region(lon, lat, cfg)]
    inside = dets.merge(passes[["cell_id", "pass_id", "date"]], on=["cell_id", "pass_id"])
    _log_lost(len(inside), len(dets))
    inside = inside.rename(columns={"p_boat": "weight", "pass_id": "scene"})
    return passes, inside.reindex(columns=_DET)  # no length, and no AIS match before match/


def _from_gfw(cfg: Config, split: Split) -> tuple[pd.DataFrame, pd.DataFrame]:
    """GFW's detections, with the passes they imply. Footprints are recovered from training days only."""
    sar = pd.read_parquet(io.raw_root() / "gfw_sar.parquet")
    x, y = to_utm(sar["lon"].to_numpy(), sar["lat"].to_numpy())  # rounded to 0.01 degree (#636)
    when = pd.to_datetime(sar["timestamp"], utc=True)
    sar = sar.assign(object=fixed.names_at(sar["lon"], sar["lat"], cfg))
    dets = sar.rename(columns={"scene_id": "scene"}).reindex(
        columns=["length_m", "matched", "scene", "object"]
    )
    dets = dets.assign(x_m=x, y_m=y, time_utc=when, date=when.dt.date, weight=1.0)
    step = cfg["engine"]["gfw_grid_deg"]
    dets = dets.assign(ix=_step(sar["lon"], step), iy=_step(sar["lat"], step))
    dets = split.train(dets.assign(in_region=_in_region(sar["lon"], sar["lat"], cfg)))

    # where a boat could be reported: GFW's grid spots at sea, not too close to shore (#646, #649)
    spots = io.read_stage("reference/gfw_spots")
    spots = spots[spots["dist_m"] >= cfg["engine"]["gfw_blind_m"]]
    spots = spots.assign(ix=_step(spots["lon"], step), iy=_step(spots["lat"], step))
    if spots.empty:
        raise ValueError(
            "reference/gfw_spots has no spot far enough from land: GFW sees nothing here"
        )
    cells = spots.groupby("cell_id")["share"].sum().rename("exposure").reset_index()
    centre = np.array([centroid(c) for c in cells["cell_id"]])
    margin = cfg["engine"]["gfw_margin_m"]
    (x0, y0), (x1, y1) = centre.min(axis=0) - margin, centre.max(axis=0) + margin
    dets = dets[dets["x_m"].between(x0, x1) & dets["y_m"].between(y0, y1)]
    found = gfw.passes(
        dets,
        cfg["engine"]["gfw_swath_max_m"],
        date.fromisoformat(cfg["engine"]["gfw_tracks_moved"]),
    )
    # shortcut: a cell is in a pass or not, by its centre; use area shares if 2 km edges ever matter
    rows = [
        cells[contains_xy(area, centre)].assign(date=day, hour=hour, track=track)
        for day, hour, track, area in found[["date", "hour", "track", "footprint"]].itertuples(
            index=False
        )
    ]
    passes = pd.concat(rows, ignore_index=True)
    passes = passes.assign(seen=passes["exposure"])

    dets = dets.assign(hour=dets["time_utc"].dt.hour)
    dets = dets.merge(
        spots[["ix", "iy", "cell_id"]], on=["ix", "iy"], how="left"
    )  # the spot's cell
    seen = dets["cell_id"].notna()
    if (off := dets[dets["in_region"] & ~seen]).size:
        log.warning(
            "%d detections (%d without an AIS match) are in the region but on land or in the strip by the shore where "
            "GFW reports nothing; left out",
            len(off),
            off["matched"].eq(False).sum(),
        )
    near = dets[seen]
    # once each, also where two passes of the same hour overlap (#641)
    inside = near.merge(passes[[*_DAY, "hour"]].drop_duplicates(), on=[*_DAY, "hour"])
    _log_lost(len(inside), len(near))
    return passes, inside[_DET]


_SOURCES = {"s1": _from_s1, "gfw": _from_gfw}


def _in_region(lon, lat, cfg: Config) -> np.ndarray:
    """Which positions are inside the region. A cell its edge cuts has the sea share of its inner part only, so
    boats beyond the edge must not count there (#643)."""
    b, lon, lat = cfg["region_bbox"], np.asarray(lon), np.asarray(lat)
    inside = (b["lon_min"] <= lon) & (lon <= b["lon_max"])
    return inside & (b["lat_min"] <= lat) & (lat <= b["lat_max"])


def _step(degrees: pd.Series, step: float) -> np.ndarray:
    return np.round(degrees.to_numpy(float) / step).astype(int)


def _log_lost(kept: int, total: int) -> None:
    if kept < total:
        log.info("%d of %d detections are not in a usable look", total - kept, total)

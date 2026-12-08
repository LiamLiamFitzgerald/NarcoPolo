"""Snapshot export (P7): freeze the plan, heat maps, sites, piers and validation into one JSON file.
The dashboard only draws what is written here (docs/specs/P7.md)."""

import json
import os
import re
from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from shapely import unary_union

from core import io
from core.config import load
from core.crs import to_wgs84
from core.schemas import SCHEMAS
from core.time import iso_week
from export.backdrop import _basemap, _read_backdrop, _read_land
from export.scene3d import _scene3d
from export.sites import (
    _UNUSUAL_U,
    _fisheries_candidates,
    _fisheries_sites,
    _links,
    _mission_mix,
    _num,
    _piers,
    _plan,
    _read_mixes,
    _read_planner,
    _sites,
    _timeline,
    dashboard_extras,
)

# What export reads (the spec's inputs that have a schema). reports/validation.json and
# patrol/plan.json are plain JSON.
_INPUTS = (
    "fuse/sites",
    "fuse/cells",
    "fuse/piers",
    "fuse/links",
    "forecast/expected",
    "coverage/exposure",
    "reference/cells",
    "reference/piers",
)
# Stand-alone 9-digit numbers (not part of a word, so the end of a hex hash such as the config hash
# is not an MMSI), IMO numbers, call-sign / MMSI fields, the internal ship_key (A12: all times are
# ISO strings, so they never look like a bare 9-digit number).
_IDENTITY = re.compile(
    r"(?<![\w.])\d{9}(?![\w.])|\bIMO[\s:#-]*\d{7}\b|call[\s_-]?sign|\bmmsi\b|ship_key",
    re.IGNORECASE,
)


def _weeks(t: date) -> list[str]:
    """The ISO week containing T and the 3 before (Global settings)."""
    monday = t - timedelta(days=t.weekday())
    return ["{}-W{:02d}".format(*iso_week(monday - timedelta(weeks=k))) for k in (3, 2, 1, 0)]


def heatmap_values(
    expected: pd.DataFrame, cells: pd.DataFrame, exposure: pd.DataFrame, week: str
) -> list[dict]:
    """Per cell for one ISO week: the four heat-map values and `observed` (small-boat exposure > 0).

    normal    mean over observed days of mu / E for dark_small     (forecast/expected, coverage)
    ratio     the week's y_week itself, for plain-language phrasing (#315)
    obs_vs_exp  log2 of the week's y_week = (sum C + 0.5) / (sum mu + 0.5) for dark_small (fuse/cells, #87)
    unusual   weekly max of U over both event types                (fuse/cells)
    agreement the 0-4 badge of the row that gave that maximum      (fuse/cells)
    exposure  summed small-boat exposure in the week               (coverage/exposure)
    A value that cannot be computed is None, never 0 (Design principle 4)."""
    year, w = week.split("-W")
    first = date.fromisocalendar(int(year), int(w), 1)
    in_week = lambda d: (d >= first) & (d <= first + timedelta(days=6))

    ex = exposure.assign(day=exposure["time_utc"].dt.date)  # UTC dates
    daily = ex[in_week(ex["day"])].groupby(["cell_id", "day"])["exposure_small"].sum()
    weekly = (
        daily.groupby("cell_id").sum().reindex(sorted(exposure["cell_id"].unique()), fill_value=0.0)
    )

    small = expected[expected["event_type"] == "dark_small"]
    small = small.assign(day=pd.to_datetime(small["date"]).dt.date)
    mu = small.set_index(["cell_id", "day"])[
        "mu"
    ]  # same level names as `daily`, or pandas misaligns
    normal = (mu / daily[daily > 0]).dropna().groupby("cell_id").mean()

    dates = pd.to_datetime(cells["date"]).dt.date
    week_rows = cells[in_week(dates)]
    scored = week_rows[week_rows["U"].notna()]  # NaN U: unscored row (#439), not a low score
    top = scored.loc[scored.groupby("cell_id")["U"].idxmax()].set_index("cell_id")
    small_rows = week_rows[week_rows["event_type"] == "dark_small"]
    # y_week is the same on every observed day of a cell's week (P6); a cell with no dark_small row has none
    y_week = (
        small_rows.groupby("cell_id")["y_week"].first()
        if "y_week" in small_rows.columns
        else pd.Series(dtype=float)
    )

    return [
        {
            "cell_id": cid,
            "observed": bool(e > 0),
            "normal": _num(normal.get(cid)) if e > 0 else None,
            "obs_vs_exp": _num(np.log2(y_week[cid])) if cid in y_week.index else None,
            # the same value as a plain ratio, for "about 2x more small boats than normal" (#315)
            "ratio": _num(y_week[cid]) if cid in y_week.index else None,
            "unusual": _num(top["U"].get(cid)),
            "agreement": None if cid not in top.index else int(top.at[cid, "agreement"]),
            "exposure": _num(e),
        }
        for cid, e in weekly.items()
    ]


def data_label(provenance: Iterable[str]) -> str:
    """'simulated', 'real' or 'mixed' from the stage files' provenance; never typed in by hand."""
    kinds = set(provenance)
    if not kinds or not kinds <= {"simulated", "real"}:
        raise ValueError(f"provenance must be non-empty 'simulated'/'real' values, got {kinds}")
    return kinds.pop() if len(kinds) == 1 else "mixed"


def scan_identities(snapshot: dict) -> None:
    """Raise on anything resembling a vessel identifier."""
    hit = _IDENTITY.search(json.dumps(snapshot))
    if hit:
        raise ValueError(f"possible vessel identifier in snapshot: {hit.group(0)!r}")


def _scan(snapshot: dict) -> None:
    """scan_identities on everything but the backdrop's pixels: base64 is not text, and a 9-digit run
    can appear in it by chance. Its bounds and attribution are still scanned."""
    bd = snapshot.get("basemap", {}).get("backdrop")
    if bd:
        snapshot = {**snapshot, "basemap": {**snapshot["basemap"], "backdrop": {**bd, "image": ""}}}
    scan_identities(snapshot)


def _legends(weeks: dict[str, list[dict]]) -> dict:
    """Colour-scale breaks computed here, so the browser only maps a value to a colour.
    Quantile breaks (6 points, 5 bins) over observed values of all shown weeks, so the same colour
    means the same value in every week. Unusual is a fixed 0 to 1; observed versus expected is
    clipped at +-3 (8 times more or less, per the spec)."""
    rows = [r for rs in weeks.values() for r in rs]

    def quantiles(key: str) -> list[float]:
        v = [r[key] for r in rows if r[key] is not None and r["observed"]]
        return (
            sorted({round(float(q), 4) for q in np.quantile(v, np.linspace(0, 1, 6))}) if v else []
        )

    return {
        "normal": {"breaks": quantiles("normal")},
        "obs_vs_exp": {"clip": 3, "breaks": quantiles("obs_vs_exp")},
        "unusual": {"breaks": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]},
        "exposure": {"breaks": quantiles("exposure")},
    }


def _daily(
    cells: pd.DataFrame, exposure: pd.DataFrame, fine_ids: list[str], days: list[date]
) -> list[dict]:
    """Per day, for the charts: radar passes, share of the 2 km sea cells covered at all and on calm passes
    (usable for small boats), and the number of cells rated unusual (U >= 0.9) and flagged. A day with no
    pass, or no scored cells, gets None, never 0 (Design principle 4)."""
    n = len(fine_ids)
    ex = exposure[exposure["cell_id"].isin(fine_ids)]
    ex = ex.assign(day=ex["time_utc"].dt.date)
    fz = cells.assign(day=pd.to_datetime(cells["date"]).dt.date)
    out = []
    for d in days:
        e, c = ex[ex["day"] == d], fz[fz["day"] == d]
        passes = int(e["pass_id"].nunique())
        out.append(
            {
                "date": d.isoformat(),
                "passes": passes,
                "covered_share": _num(e.loc[e["covered_frac"] > 0, "cell_id"].nunique() / n)
                if passes
                else None,
                "calm_share": _num(e.loc[e["exposure_small"] > 0, "cell_id"].nunique() / n)
                if passes
                else None,
                "unusual_cells": int(c.loc[c["U"] >= _UNUSUAL_U, "cell_id"].nunique())
                if len(c)
                else None,
                "flagged_cells": int(c.loc[c["bh_flag"], "cell_id"].nunique()) if len(c) else None,
            }
        )
    return out


def _hours(stops: list[dict]) -> float | None:
    if len(stops) < 2:
        return None
    span = pd.Timestamp(stops[-1]["arrival_utc"]) - pd.Timestamp(stops[0]["arrival_utc"])
    return _num(span.total_seconds() / 3600)


def _figures(sites: list[dict], week_rows: list[dict], plan: dict, cfg: Any) -> dict:
    """Headline numbers for the dashboard's figures strip, so the browser computes none of them. The site
    counts are drop-off sites; fisheries candidates (#321) are counted on their own."""
    p = cfg.get("patrol", {})
    fisheries = [s for s in sites if s["lens"] == "fisheries"]
    sites = [s for s in sites if s["lens"] != "fisheries"]
    return {
        "sites": len(sites),
        "flagged": sum(s["bh_flag"] for s in sites),
        "candidates": min(int(p.get("top_sites", 15)), len(sites)),
        "fisheries": len(fisheries),
        "ship_h": _hours(plan.get("ship", [])),
        "ship_budget_h": float(p.get("ship_budget_h", 24)),  # spec defaults
        "aircraft_h": _hours(plan.get("aircraft", [])),
        "aircraft_budget_h": float(p.get("aircraft_budget_h", 4)),
        "observed_share": _num(sum(r["observed"] for r in week_rows) / len(week_rows))
        if week_rows
        else None,
    }


def _read_optional(name: str) -> pd.DataFrame | None:
    """A stage file other modules add later (#360): None until core.schemas declares it and it exists."""
    if name not in SCHEMAS or not io.has_stage(name):
        return None
    return io.read_stage(
        name
    )  # a stale or broken file fails loudly (#442), never reads as "no data"


def build_snapshot(*, validation_path: Path | None = None) -> dict:
    """Read the stage files and patrol/plan.json, write export/snapshot.json (under the data root)
    through core.io, which checks it with core.schemas.check_json and stamps it."""
    cfg, cfg_hash = load(io.CONFIG_PATH)
    t = io.read_snapshot()["T"]
    f = {n: io.read_stage(n) for n in _INPUTS}

    ref = f["reference/cells"]
    fine = ref[ref["level"] == 2000]
    b = fine.geometry.bounds
    (lon0, lat0), (lon1, lat1) = to_wgs84(b.minx, b.miny), to_wgs84(b.maxx, b.maxy)
    geometry = {
        cid: [round(float(v), 5) for v in box]
        for cid, *box in zip(fine["cell_id"], lon0, lat0, lon1, lat1, strict=True)
    }

    weeks = _weeks(t)
    vpath = (
        validation_path
        or Path(os.environ.get("NARCO_REPORTS", io.ROOT / "reports")) / "validation.json"
    )
    label = data_label(io.read_provenance(n) for n in _INPUTS)

    year, wk = weeks[0].split("-W")
    first = date.fromisocalendar(int(year), int(wk), 1)
    sites = _sites(
        f["fuse/sites"],
        _links(f["fuse/links"]),
        _timeline(f["fuse/links"], f["coverage/exposure"], t, first, int(cfg["p6"]["link_days"])),
    )
    lens = {s["id"]: s["lens"] for s in sites}
    top = int(cfg.get("patrol", {}).get("top_sites", 15))  # the spec's default
    fish = _read_optional("fuse/fisheries")  # #321: switches on when P6's file exists
    if fish is not None:
        label = data_label([label, io.read_provenance("fuse/fisheries")])
        sites += _fisheries_sites(_fisheries_candidates(fish, t, top), ref)
    areas = _read_optional("reference/closed_areas")  # #322
    raw_plan = io.read_json_stage("patrol/plan")
    plan = _plan(raw_plan, lens)
    land = _read_land()
    # #409 (Liam, 29 Nov): the 3D view's events come from match/events, the one extra input it reads
    events = _read_optional("match/events")
    if events is not None:
        label = data_label([label, io.read_provenance("match/events")])
    cell_weeks = {
        w: heatmap_values(f["forecast/expected"], f["fuse/cells"], f["coverage/exposure"], w)
        for w in weeks
    }
    snap = {
        "meta": {
            "data_label": label,
            "generated_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "region": dict(cfg["region_bbox"]),
            "T": t.isoformat(),
            "top_sites": top,
            "figures": _figures(sites, cell_weeks[weeks[-1]], plan, cfg),
            "mission_mix": _mission_mix(cfg, _read_mixes(), t, lens),
            # the planner's travel hours (#441); None until patrol wrote them for this T
            "planner": _read_planner(t),
            "week": weeks[-1],
            "weeks": weeks,
            "config_hash": cfg_hash,
        },
        "basemap": {
            **_basemap(unary_union(list(fine.geometry)), land, areas),
            # a GeoJSON foreign member, so the snapshot keeps exactly its seven top-level keys
            **({"backdrop": bd} if (bd := _read_backdrop(t)) else {}),
        },
        "cells": {
            "geometry": geometry,
            "weeks": cell_weeks,
            # Overlay layers (spec: inshore_frac >= 0.1, shipping lanes, exclusion zones)
            "layers": {
                "inshore": list(fine.loc[fine["inshore_frac"] >= 0.1, "cell_id"]),
                "lane": list(fine.loc[fine["lane"], "cell_id"]),
                "exclusion": list(fine.loc[fine["exclusion"], "cell_id"]),
            },
            # Not a top-level key: core.schemas.check_json requires exactly the seven spec keys.
            "legends": _legends(cell_weeks),
            # per day from the first shown Monday to T, for the trend and coverage charts
            "daily": _daily(
                f["fuse/cells"],
                f["coverage/exposure"],
                list(fine["cell_id"]),
                [first + timedelta(days=k) for k in range((t - first).days + 1)],
            ),
            # #409: the 3D view; inside `cells` because check_json allows exactly the seven spec keys
            "scene3d": _scene3d(f, events, fish, raw_plan, land, t, cfg),
        },
        "sites": sites,
        "piers": _piers(f["reference/piers"], f["fuse/piers"]),
        "plan": plan,
        "validation": json.loads(vpath.read_text()) if vpath.exists() else None,  # not run yet
    }
    dashboard_extras(snap, land, cfg)
    _scan(snap)
    # the stamp only decides which config keys make the file stale: a mixed snapshot uses the
    # simulated set, which is a superset of the real one
    io.write_json_stage("export/snapshot", snap, "real" if label == "real" else "simulated")
    return snap


def run() -> None:
    """Entry point for `make all`."""
    build_snapshot()

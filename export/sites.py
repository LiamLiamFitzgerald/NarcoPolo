"""The snapshot's records (#446): sites with their links and timelines, fisheries candidates, piers, the
patrol plan and its mission mixes, and the readable places the dashboard shows (#441). Also the small value
helpers the other export modules share."""

import json
import re
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from core import io
from core.crs import to_utm, to_wgs84


def _num(v: Any) -> float | None:
    return None if v is None or pd.isna(v) else round(float(v), 4)


def _lonlat(x: Any, y: Any) -> dict:
    lon, lat = to_wgs84(x, y)
    return {"lon": round(float(lon), 5), "lat": round(float(lat), 5)}


_UNUSUAL_U = (
    0.9  # the spec's "U >= 0.9" agreement threshold, reused for the daily count of unusual cells
)
_HALF_LIFE_D = 30  # S is the sum of L with a 30-day half-life (docs/shared.md, Measures)


def _links(df: pd.DataFrame) -> dict[str, list[dict]]:
    """Per site, the link scores behind S, oldest first, each with its decayed weight (they add up to S)."""
    out: dict[str, list[dict]] = {}
    for r in df.sort_values("age_days", ascending=False).to_dict("records"):
        w = float(r["L"]) * 0.5 ** (float(r["age_days"]) / _HALF_LIFE_D)
        out.setdefault(str(r["site_id"]), []).append(
            {"age_days": _num(r["age_days"]), "L": _num(r["L"]), "weight": _num(w)}
        )
    return out


# The briefing card's three evidence checks (#314) from P6's fuse/sites columns (#320): card key, column.
# A missing column or an NA (check_outside_fishing where no inshore map exists) is None, "not available".
# The browser never derives a check.
_CHECKS = (
    ("rare_slowdown", "check_rare_slowdown"),  # a ship slowed where ships rarely slow
    ("boats_after", "check_followup_seen"),  # small boats seen nearby afterwards
    ("outside_fishing", "check_outside_fishing"),  # outside normal fishing activity; nullable
)


def _flag_or_none(v: Any) -> bool | None:
    return None if v is None or pd.isna(v) else bool(v)


def _minutes(hours: Any, n: int) -> list[float | None]:
    """Sea travel minutes from P6's per-pier hours (top_piers_hours, top_harbours_hours), the first 3;
    [None] * n where the column is missing."""
    if not isinstance(hours, list | tuple | np.ndarray):
        return [None] * min(3, n)
    return [_num(float(h) * 60) for h in hours][:3]


def _timeline(
    links: pd.DataFrame, exposure: pd.DataFrame, t: date, start: date, link_days: int
) -> dict[str, list[dict]]:
    """Per site, each ship slowdown since `start` (oldest first) with the radar passes over the site's
    2 km cell in the `link_days` after it. A pass is "calm" (small boats visible) or "rough" (small boats
    unobserved). Whether a small boat was seen on a pass needs detect events (#320), so `seen` is None:
    never False, because nobody has looked it up (Design principle 4)."""
    ages = links.assign(day=[t - timedelta(days=int(a)) for a in links["age_days"]])
    ages = ages[ages["day"] >= start]
    ex = exposure[exposure["cell_id"].isin(set(ages["site_id"])) & (exposure["covered_frac"] > 0)]
    ex = ex.assign(day=ex["time_utc"].dt.date).sort_values("time_utc")
    by_cell = {c: g for c, g in ex.groupby("cell_id")}
    out: dict[str, list[dict]] = {}
    for r in ages.sort_values("day").to_dict("records"):
        g = by_cell.get(r["site_id"])
        after = (
            g[(g["day"] >= r["day"]) & (g["day"] <= r["day"] + timedelta(days=link_days))]
            if g is not None
            else g
        )
        out.setdefault(str(r["site_id"]), []).append(
            {
                "date": r["day"].isoformat(),
                "L": _num(r["L"]),
                "passes": []
                if after is None
                else [
                    {
                        "date": p["day"].isoformat(),
                        "state": "calm" if p["exposure_small"] > 0 else "rough",
                    }
                    for p in after.to_dict("records")
                ],
            }
        )
    return out


def _sites(
    df: pd.DataFrame,
    links: dict[str, list[dict]] | None = None,
    timeline: dict[str, list[dict]] | None = None,
) -> list[dict]:
    links, timeline = links or {}, timeline or {}
    return [
        {
            "id": r["site_id"],
            **_lonlat(r["x_m"], r["y_m"]),
            "S": _num(r["S"]),
            "p_perm": _num(r["p_perm"]),
            "bh_flag": bool(r["bh_flag"]),
            "recurrence": int(r["recurrence"]),
            "agreement": int(r["agreement"]),
            # D1 (#176): what the dashboard shows; the raw 0-4 count double-counts detectors that share counts
            "agreement_merged": None
            if pd.isna(r.get("agreement_merged"))
            else int(r["agreement_merged"]),
            "followup_unobserved": int(r["followup_unobserved"]),
            "followup_pending": int(r["followup_pending"]),
            # D1 (#176): the dashboard ranks sites by p_site; None where the site model gave none
            "p_site": _num(r.get("p_site")),
            "links": links.get(str(r["site_id"]), []),
            # the briefing lens that put the site here (#313): every site P6 writes today is a drop-off
            # site; a `lens` column from P6 (fisheries, #321) takes over when it exists
            "lens": str(r["lens"]) if "lens" in r and isinstance(r["lens"], str) else "dropoff",
            "reasons": [str(x) for x in r["reasons"]],
            "top_piers": [str(x) for x in r["top_piers"]][:3],
            # sea travel minutes to each top pier, from P6's top_piers_hours (#320); None until it exists
            "top_pier_minutes": _minutes(r.get("top_piers_hours"), len(r["top_piers"])),
            "checks": {k: _flag_or_none(r.get(col)) for k, col in _CHECKS},
            "timeline": timeline.get(str(r["site_id"]), []),
        }
        for r in df.sort_values("S", ascending=False).to_dict("records")
    ]


def _piers(df: pd.DataFrame, scores: pd.DataFrame) -> list[dict]:
    """Road-access piers only, with the pier score P_j from fuse/piers (#88); None if P6 gave it none."""
    pj = scores.set_index("pier_id")["P_j"]
    return [
        {
            "id": r["pier_id"],
            "name": r["name"],
            **_lonlat(r["geometry"].x, r["geometry"].y),
            "P_j": _num(pj.get(r["pier_id"])),
        }
        for r in df[df["road_access"]].to_dict("records")
    ]


def _fisheries_candidates(fish: pd.DataFrame, t: date, top: int) -> pd.DataFrame:
    """The latest week <= T of fuse/fisheries, flagged cell-weeks first, then by y_fish, the top `top` (#321).
    patrol._fisheries_inputs makes the same choice for the mission-mix plans."""
    weeks = pd.to_datetime(fish["week"]).dt.date
    if not (weeks <= t).any():
        return fish.iloc[0:0]
    week = fish[weeks == weeks[weeks <= t].max()]
    return week.sort_values(["flag", "y_fish"], ascending=[False, False], kind="stable").head(top)


def _fisheries_sites(fish: pd.DataFrame, ref: pd.DataFrame) -> list[dict]:
    """Fisheries candidates as sites (#321): position = the 2 km cell's centre; drop-site-only fields are
    None or [], never 0 (they were never computed for these cells)."""
    centre = ref.set_index("cell_id").geometry.centroid
    out = []
    for r in fish.to_dict("records"):
        c = centre[r["cell_id"]]
        out.append(
            {
                "id": str(r["cell_id"]),
                **_lonlat(c.x, c.y),
                "lens": "fisheries",
                "week": pd.Timestamp(r["week"]).date().isoformat(),
                "flag": bool(r["flag"]),
                "y_fish": _num(r["y_fish"]),
                "y_fish_lo": _num(r["y_fish_lo"]),
                "y_fish_hi": _num(r["y_fish_hi"]),
                "in_closed_area": _flag_or_none(r["in_closed_area"]),
                "reasons": [str(x) for x in r["reasons"]],
                "top_piers": [str(x) for x in r["top_harbours"]][:3],
                "top_pier_minutes": _minutes(r["top_harbours_hours"], len(r["top_harbours"])),
                "S": None, "p_perm": None, "bh_flag": None, "recurrence": None, "agreement": None,
                "agreement_merged": None, "followup_unobserved": None, "followup_pending": None, "p_site": None,
                "links": [], "timeline": [], "checks": {k: None for k, _ in _CHECKS},
            }
        )  # fmt: skip
    return out


def _mission_mix(cfg: Any, mixes: dict | None, t: date, lens: dict[str, str]) -> dict:
    """The mission-mix slider (#316, #338). `wanted`: the presets in patrol.mission_mixes; `ready`: the mixes
    with a ship and an aircraft plan. 0 % fisheries is `plan` itself; the others come from patrol's
    patrol/plan_mixes.json (a P7-only file, not a stage file) when it was made for this T. Without fisheries
    data patrol writes no other mix, so `ready` stays [0]."""
    wanted = [int(m) for m in cfg.get("patrol", {}).get("mission_mixes", [0])]
    plans = {}
    if mixes and mixes.get("T") == t.isoformat():
        plans = {
            str(m): _plan(p, lens)
            for m, p in mixes.get("plans", {}).items()
            if int(m) in wanted and int(m) != 0 and {"ship", "aircraft"} <= set(p)
        }
    ready = sorted({0, *(int(m) for m in plans)})
    return {"wanted": sorted({0, *wanted}), "ready": ready, "plans": plans}


def _read_planner(t: date) -> dict | None:
    """patrol's plan_hours.json (#441), the travel hours the dashboard's planner adds up, when it was made
    for this T; None otherwise, and the dashboard then says the route cannot be changed."""
    path = io.data_root() / "patrol" / "plan_hours.json"
    hours = json.loads(path.read_text()) if path.exists() else None
    if hours is None or hours.get("T") != t.isoformat():
        return None
    return {k: hours[k] for k in ("keys", "assets", "hours")}


_COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def _site_kind(s: dict, coast_km: float | None, harbour_km: float | None, k: Any) -> str:
    """What a drop-off place could be (#441, moved from the dashboard): routine inside a known harbour or
    anchorage area, inshore near the coast or a harbour, a drop-off where links run far above normal,
    else a ship-to-ship meeting. A rough guess from position and the card's own numbers."""
    reasons = s["reasons"]
    if len(reasons) > 2 and "Inside the known" in reasons[2]:
        return "routine"
    if (coast_km is not None and coast_km < k["coast_km"]) or (
        harbour_km is not None and harbour_km < k["harbour_km"]
    ):
        return "inshore"
    seen, normal = s.get("seen"), s.get("normal")
    if seen is not None and normal and seen / normal >= k["dropoff_ratio"]:
        return "dropoff"
    return "meeting"


def dashboard_extras(snap: dict, land: BaseGeometry | None, cfg: Any) -> None:
    """In place, the numbers the dashboard used to work out itself (#441): each site's readable place
    ("12 km NE of Drogheda", from the nearest road-access pier), its area (that pier's name), the distance
    to the coast, for drop-off sites the seen and normal counts of the first reason with their ratio and
    the kind of place; and the unusual-score shading threshold. Distances are in UTM metres; land is in
    UTM too, None without a land layer (then coast_km is None, never a made-up distance)."""
    k = cfg["export"]["site_kind"]
    piers = [(p["name"], *map(float, to_utm(p["lon"], p["lat"]))) for p in snap["piers"]]
    for s in snap["sites"]:
        x, y = map(float, to_utm(s["lon"], s["lat"]))
        pt = Point(x, y)
        near = min(
            ((np.hypot(px - x, py - y) / 1000, n, px, py) for n, px, py in piers), default=None
        )
        if near is None:
            s["place"], s["area"], harbour_km = None, None, None
        else:
            harbour_km, name, px, py = near
            compass = _COMPASS[
                int(np.floor(np.degrees(np.arctan2(x - px, y - py)) % 360 / 45 + 0.5)) % 8
            ]
            s["area"] = name
            s["place"] = (
                f"At {name}"
                if harbour_km < k["at_km"]
                else f"{int(harbour_km + 0.5)} km {compass} of {name}"
            )
        s["coast_km"] = None if land is None else _num(land.distance(pt) / 1000)
        if s["lens"] != "fisheries":
            first = s["reasons"][0] if s["reasons"] else ""
            seen, normal = re.match(r"(\d+) ", first), re.search(r"against (\d+(?:\.\d+)?)", first)
            s["seen"] = int(seen.group(1)) if seen else None
            s["normal"] = float(normal.group(1)) if normal else None
            s["times_normal"] = (
                _num(s["seen"] / s["normal"]) if s["seen"] is not None and s["normal"] else None
            )
            s["kind"] = _site_kind(s, s["coast_km"], harbour_km, k)
    snap["cells"]["legends"]["unusual"]["min"] = _UNUSUAL_U


def _read_mixes() -> dict | None:
    path = io.data_root() / "patrol" / "plan_mixes.json"
    return json.loads(path.read_text()) if path.exists() else None


def _plan(plan: dict, lens: dict[str, str] | None = None) -> dict:
    """Stops get WGS 84 positions for the map (x_m and y_m stay in patrol/plan.json) and `at_h`, hours
    from the asset's first stop, so the schedule chart needs no date arithmetic in the browser. A stop at
    a site also gets the lens that put the site on the shortlist (#316); the base gets none."""
    lens = lens or {}
    t0 = {a: pd.Timestamp(st[0]["arrival_utc"]) for a, st in plan.items() if st}
    return {
        asset: [
            {
                "id": s["id"],
                "arrival_utc": s["arrival_utc"],
                "at_h": _num((pd.Timestamp(s["arrival_utc"]) - t0[asset]).total_seconds() / 3600),
                "dwell_h": s["dwell_h"],
                **_lonlat(s["x_m"], s["y_m"]),
                # a stop patrol labelled (a fisheries candidate, #338) keeps its lens; site ids can repeat
                # across lenses, so a drop-off site's lens is looked up only for unlabelled stops
                **(
                    {"lens": s.get("lens") or lens[s["id"]]}
                    if s.get("lens") or s["id"] in lens
                    else {}
                ),
                **{
                    k: s[k]
                    for k in ("exploration", "not_significant", "stand_in", "reason")
                    if k in s
                },
            }
            for s in stops
        ]
        for asset, stops in plan.items()
    }

"""Where Sentinel-1 looked, recovered from GFW's radar detections (#562).

GFW's gridded rows carry no scene id, so a pass that saw nothing somewhere leaves no trace there. But the satellites
repeat their ground tracks every 12 days: detections stacked by (day in the cycle, hour) fill in each track's swath,
and a pass took place on a day when that track has any detection at all, anywhere along it.
"""

from datetime import date

import numpy as np
import pandas as pd
import shapely

CYCLE_DAYS = 12  # Sentinel-1's repeat cycle (ESA); every satellite of the constellation flies it


def passes(dets: pd.DataFrame, swath_max_m: float, moved: date) -> pd.DataFrame:
    """One row per pass: date, hour, track, footprint (a polygon in EPSG:32629).

    dets: x_m, y_m, time_utc of every detection over an area much longer than a swath is wide. Passes with the same
    cycle day and hour share a track unless together they are wider than swath_max_m, or one is from before the day the
    constellation changed satellites and shifted its tracks (moved) and the other is not: a shifted pass that saw boats
    in one strip only fits inside the old swath, and would claim all of it (#650). A footprint reaches only as far north and south as that pass
    detected something, so a pass cut short never claims an empty look. Known-answer test: test_gfw.py.
    """
    t = dets["time_utc"]
    dets = pd.DataFrame(
        {"x": dets["x_m"], "y": dets["y_m"], "date": t.dt.date, "hour": t.dt.hour}
    ).reset_index(drop=True)
    longest = _sides(_hull(dets[["x", "y"]].to_numpy()))[1]
    if longest < 2 * swath_max_m:
        raise ValueError(
            f"detections span {longest / 1000:.0f} km: too little of each swath to recover where it looked; "
            "fetch GFW radar for a wider area (e.g. the data-ireland-eu release)"
        )
    cycle = pd.Series([d.toordinal() % CYCLE_DAYS for d in dets["date"]], index=dets.index)
    rows = []
    for (day, hour, late), group in dets.groupby([cycle, "hour", dets["date"] >= moved]):
        seen = {
            (d, k): xy
            for d, g in group.groupby("date")
            for k, xy in enumerate(_swaths(g[["x", "y"]].to_numpy(), swath_max_m, f"{d} {hour}h"))
        }
        hulls = {d: _hull(xy) for d, xy in seen.items()}
        tracks: list[shapely.Geometry] = []
        member: dict = {}
        for d in sorted(
            seen, key=lambda d: (-len(seen[d]), d)
        ):  # the fullest passes settle the tracks
            grown = [shapely.union(h, hulls[d]).convex_hull for h in tracks]
            width = [_sides(g)[0] for g in grown]
            fits = [i for i, w in enumerate(width) if w <= swath_max_m]
            if fits:
                i = min(fits, key=lambda i: width[i] - _sides(tracks[i])[0])
                tracks[i] = grown[i]
            else:
                i = len(tracks)
                tracks.append(hulls[d])
            member[d] = i
        for d, i in sorted(member.items()):
            y = seen[d][:, 1]
            x0, _, x1, _ = tracks[i].bounds
            strip = shapely.box(x0, y.min(), x1, y.max())
            rows.append(
                (
                    d[0],
                    hour,
                    f"{day}_{hour}_{'b' if late else ''}{i}",
                    shapely.intersection(tracks[i], strip),
                )
            )
    return pd.DataFrame(rows, columns=["date", "hour", "track", "footprint"])


def _swaths(xy: np.ndarray, swath_max_m: float, when: str) -> list[np.ndarray]:
    """One hour's detections split into passes: usually one, two if they are wider than one swath. Since July 2026 two
    satellites can pass in the same hour, 770-850 km wide together over the Netherlands (#641). Their hull would claim
    the unseen sea between them, so cut along the widest empty strip that leaves two swaths, or raise."""
    if _sides(_hull(xy))[0] <= swath_max_m:
        return [xy]
    best, parts = 0.0, None
    # ground tracks lean at most 20 degrees from north up to 61N (98 degree orbit), plus a few for the map's own turn
    for lean in np.radians(np.arange(-30, 31)):
        across = xy @ [np.cos(lean), np.sin(lean)]
        s = np.sort(across)
        cut = int(np.argmax(np.diff(s)))
        gap = s[cut + 1] - s[cut]
        if gap > best and max(s[cut] - s[0], s[-1] - s[cut + 1]) <= swath_max_m:
            best, parts = gap, [xy[across <= s[cut]], xy[across > s[cut]]]
    if parts is None:
        width = _sides(_hull(xy))[0] / 1000
        raise ValueError(
            f"detections of {when} are {width:.0f} km across, wider than a swath, and don't split into two: "
            "cannot tell where the satellites looked"
        )
    return parts


def _hull(xy: np.ndarray) -> shapely.Geometry:
    return shapely.convex_hull(shapely.MultiPoint(xy))


def _sides(geom: shapely.Geometry) -> tuple[float, float]:
    """(shorter, longer) side of the tightest rectangle around geom; 0 for a point's or a line's missing side."""
    corners = shapely.get_coordinates(shapely.oriented_envelope(geom))
    steps = np.hypot(*np.diff(corners, axis=0).T)[:2]
    if len(steps) < 2:
        return 0.0, float(steps.sum())
    return float(steps.min()), float(steps.max())

"""Europe at Ireland's detail, as sea-area tiles for the 3D map.

Same idea as the Ireland analysis: a cargo/carrier ship slows (<2 knots), then radar sees vessels with no AIS
within about 6 km (here: the 3x3 neighbourhood of ~11 km cells) and 3 days. Observed links per cell are compared
with what the cell's own background rate of no-AIS radar vessels would give (Poisson, mid-p not needed for ranking);
places are ranked by -log10 p. Cells where ships slow on more than half of all days are anchorages, not sites.

    python -m export.europe_tiles RAW_DIR OUT_DIR   (the dashboard reads OUT_DIR as eu_tiles/ next to index.html)
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import poisson


def build(RAW: str, out: str) -> None:
    """RAW_DIR, OUT_DIR as in the module docstring."""
    OUT = Path(out)
    OUT.mkdir(parents=True, exist_ok=True)
    B = (-11.0, 35.0, 30.0, 61.0)
    DLAT, DLON = 0.1, 0.15  # ~11 x 10 km cells at 50 N
    NX, NY = round((B[2] - B[0]) / DLON), round((B[3] - B[1]) / DLAT)
    IE = (-11.0, 51.0, -5.3, 55.6)  # Ireland has its own, finer analysis
    REGIONS = [  # name, bbox (lon0, lat0, lon1, lat1): sea areas, first match wins
        ("irish_sea_east", "Irish Sea (east) and Scotland west", (-5.3, 51.0, -2.5, 59.5)),
        ("channel", "English Channel", (-6.0, 48.3, 2.5, 51.2)),
        ("north_sea", "North Sea", (-4.0, 51.2, 9.5, 61.0)),
        ("skagerrak", "Skagerrak, Kattegat and western Baltic", (9.5, 53.5, 16.0, 61.0)),
        ("baltic", "Baltic Sea", (16.0, 53.5, 30.0, 61.0)),
        ("biscay", "Celtic Sea and Bay of Biscay", (-11.0, 43.0, -1.0, 51.0)),
        ("iberia", "Iberian Atlantic", (-11.0, 35.0, -5.6, 43.0)),
        ("alboran", "Alboran Sea and Balearics", (-5.6, 35.0, 4.5, 42.5)),
        ("lion", "Gulf of Lion and Ligurian Sea", (2.0, 41.5, 10.5, 44.8)),
        ("tyrrhenian", "Tyrrhenian Sea and Sicily", (7.5, 35.0, 16.0, 41.5)),
        ("adriatic", "Adriatic and Ionian Seas", (12.0, 35.0, 21.5, 46.0)),
        ("aegean", "Aegean and eastern Mediterranean", (21.5, 35.0, 30.0, 41.5)),
    ]

    ix = lambda lon: np.clip(((np.asarray(lon) - B[0]) / DLON).astype(np.int64), 0, NX - 1)
    iy = lambda lat: np.clip(((np.asarray(lat) - B[1]) / DLAT).astype(np.int64), 0, NY - 1)

    # ---- one pass over presence: normal activity and slowdown cell-days ----
    pf = pq.ParquetFile(f"{RAW}/gfw_presence.parquet")
    first = pd.read_parquet(f"{RAW}/gfw_presence.parquet", columns=["date"]).date
    D0, D1 = pd.Timestamp(first.min()), pd.Timestamp(first.max())
    ND = (D1 - D0).days + 1
    hours = np.zeros(NX * NY)
    slow_keys = []
    for rb in pf.iter_batches(
        columns=["lon", "lat", "date", "speed_bin", "vessel_type", "hours"], batch_size=3_000_000
    ):
        d = rb.to_pandas()
        c = ix(d.lon) * NY + iy(d.lat)
        np.add.at(hours, c, d.hours.to_numpy())
        m = (
            (d.speed_bin == "<2") & d.vessel_type.isin(["cargo", "carrier"]) & (d.hours > 0)
        ).to_numpy()
        day = (pd.to_datetime(d.date[m]) - D0).dt.days.to_numpy()
        slow_keys.append(c[m] * ND + day)
    slow = np.unique(np.concatenate(slow_keys))
    del slow_keys
    sc, sd = slow // ND, slow % ND
    slow_days = np.bincount(sc, minlength=NX * NY)
    print("presence done:", ND, "days,", len(slow), "slowdown cell-days")

    # ---- radar vessels with no AIS, per cell-day, summed over the 3x3 neighbourhood ----
    sar = pd.read_parquet(f"{RAW}/gfw_sar.parquet", columns=["timestamp", "lon", "lat", "matched"])
    sar["ts"] = pd.to_datetime(sar.timestamp, utc=True)
    dk = sar[~sar.matched.astype(bool)]
    dday = ((dk.ts.dt.tz_localize(None) - D0).dt.days).clip(0, ND - 1).to_numpy()
    dx, dy = ix(dk.lon), iy(dk.lat)
    dark_total = np.zeros((NX, NY))
    np.add.at(dark_total, (dx, dy), 1)
    nb = np.zeros_like(dark_total)  # 3x3 neighbourhood totals
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            nb += np.roll(np.roll(dark_total, a, 0), b, 1)
    # links: for each slowdown cell-day, no-AIS radar vessels in the neighbourhood on the next 3 days
    by_cd = {}
    for x, y, d in zip(dx, dy, dday):
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                k = ((x + a) * NY + (y + b)) * ND + d
                by_cd[k] = by_cd.get(k, 0) + 1
    obs = np.zeros(NX * NY)
    for c, d in zip(sc, sd):
        n = (
            by_cd.get(c * ND + d + 1, 0)
            + by_cd.get(c * ND + d + 2, 0)
            + by_cd.get(c * ND + d + 3, 0)
        )
        if n:
            obs[c] += n
    exp = slow_days * 3 * (nb.reshape(-1) / ND)
    print("links done")

    # ---- tiles ----
    T = sar.ts.max()
    recent = sar[sar.ts > T - pd.Timedelta(days=30)]
    cx = lambda i: B[0] + (i + 0.5) * DLON
    cy = lambda j: B[1] + (j + 0.5) * DLAT
    inbox = lambda lo, la, bb: bb[0] <= lo < bb[2] and bb[1] <= la < bb[3]
    region_of = {}
    for c in range(NX * NY):
        lo, la = cx(c // NY), cy(c % NY)
        if inbox(lo, la, IE):
            continue
        for rid, _, bb in REGIONS:
            if inbox(lo, la, bb):
                region_of[c] = rid
                break
    index = []
    for rid, name, bb in REGIONS:
        cs = [c for c, r in region_of.items() if r == rid]
        norm = {c: hours[c] / ND for c in cs if hours[c] > 0}
        anch = [c for c in cs if slow_days[c] > 0.5 * ND]
        cand = []
        for c in cs:
            o, e = obs[c], exp[c]
            if o < 3 or slow_days[c] > 0.5 * ND or e <= 0:
                continue
            p = poisson.sf(o - 1, e)
            cand.append((-math.log10(max(p, 1e-12)), o / e, c, int(o), float(e)))
        cand.sort(reverse=True)
        kept = []
        for S, _ratio, c, o, e in cand:
            lo, la = cx(c // NY), cy(c % NY)
            if any(
                math.hypot((lo - a) * math.cos(la * math.pi / 180) * 111, (la - b) * 111) < 25
                for a, b, *_ in kept
            ):
                continue
            kept.append((lo, la, S, o, e, int(slow_days[c])))
            if len(kept) == 15:
                break
        sites = [
            {
                "id": f"{rid}_{k + 1}",
                "lens": "dropoff",
                "lon": round(lo, 3),
                "lat": round(la, 3),
                "S": round(S, 2),
                "reasons": [
                    f"{o} radar vessels with no AIS appeared within about 10 km and 3 days of a cargo/carrier slowdown here, against {e:.1f} expected.",
                    f"{sd_} slowdown days in this cell in two years (GFW).",
                    "Ranked by how far links run above normal; worth checking, not proof.",
                ],
            }
            for k, (lo, la, S, o, e, sd_) in enumerate(kept)
        ]
        rr = recent[
            (recent.lon >= bb[0])
            & (recent.lon < bb[2])
            & (recent.lat >= bb[1])
            & (recent.lat < bb[3])
        ]
        rr = rr[~((rr.lon > IE[0]) & (rr.lon < IE[2]) & (rr.lat > IE[1]) & (rr.lat < IE[3]))]
        tile = {
            "id": rid,
            "name": name,
            "bbox": bb,
            "cell": [DLON, DLAT],
            "T": str(T.date()),
            "cells": [
                [round(cx(c // NY), 3), round(cy(c % NY), 3), round(float(v), 4)]
                for c, v in norm.items()
            ],
            "anchorages": [[round(cx(c // NY), 3), round(cy(c % NY), 3)] for c in anch],
            "sites": sites,
            "radar": [
                [round(a, 4), round(b, 4), round((T - t).total_seconds() / 86400, 1), int(m)]
                for a, b, t, m in zip(rr.lon, rr.lat, rr.ts, rr.matched.astype(bool))
            ],
        }
        (OUT / f"{rid}.json").write_text(json.dumps(tile, separators=(",", ":")))
        index.append(
            {
                "id": rid,
                "name": name,
                "bbox": bb,
                "sites": len(sites),
                "top": sites[0]["S"] if sites else None,
            }
        )
        print(
            rid,
            len(tile["cells"]),
            "cells",
            len(sites),
            "sites",
            len(tile["radar"]),
            "radar",
            len(anch),
            "anchorages",
        )
    (OUT / "index.json").write_text(json.dumps(index, separators=(",", ":")))


def main(argv: list[str] | None = None) -> None:
    build(*(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    main()

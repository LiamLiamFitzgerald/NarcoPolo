"""Europe overview for the dashboard (#415): a 0.25-degree grid of real GFW data (presence + Sentinel-1 detections).

    python -m export.europe_overview RAW_DIR LAND_GEOJSON OUT_JSON

RAW_DIR holds gfw_presence.parquet and gfw_sar.parquet (e.g. the data-ireland-eu release); LAND_GEOJSON is Natural Earth
10m land. The dashboard reads OUT_JSON as europe.json next to index.html; without it the Europe screens say so."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from shapely.geometry import box, shape
from shapely.ops import unary_union

B = (-11.0, 35.0, 30.0, 61.0)
G = 0.25
NX, NY = int((B[2] - B[0]) / G), int((B[3] - B[1]) / G)
idx = lambda lon, lat: (
    np.clip(((lon - B[0]) / G).astype(int), 0, NX - 1),
    np.clip(((lat - B[1]) / G).astype(int), 0, NY - 1),
)


def build(RAW: str, LAND: str, OUT: str) -> None:
    """RAW_DIR, LAND_GEOJSON, OUT_JSON as in the module docstring."""
    slow = np.zeros((NX, NY))
    allh = np.zeros((NX, NY))
    pf = pq.ParquetFile(f"{RAW}/gfw_presence.parquet")
    for rb in pf.iter_batches(columns=["lon", "lat", "speed_bin", "hours"], batch_size=2_000_000):
        d = rb.to_pandas()
        i, j = idx(d.lon.to_numpy(), d.lat.to_numpy())
        h = d.hours.to_numpy()
        np.add.at(allh, (i, j), h)
        m = (d.speed_bin == "<2").to_numpy()
        np.add.at(slow, (i[m], j[m]), h[m])
    sar = pd.read_parquet(f"{RAW}/gfw_sar.parquet", columns=["timestamp", "lon", "lat", "matched"])
    sar["m"] = pd.to_datetime(sar.timestamp).dt.strftime("%Y-%m")
    i, j = idx(sar.lon.to_numpy(), sar.lat.to_numpy())
    sar["c"] = i * NY + j
    dk = sar[~sar.matched.astype(bool)]
    dark = np.bincount(dk.c, minlength=NX * NY).reshape(NX, NY)
    mat = np.bincount(sar[sar.matched.astype(bool)].c, minlength=NX * NY).reshape(NX, NY)
    months = sorted(sar.m.unique())
    cells = [
        [
            int(a),
            int(b),
            round(float(slow[a, b]), 1),
            round(float(allh[a, b]), 1),
            int(dark[a, b]),
            int(mat[a, b]),
        ]
        for a in range(NX)
        for b in range(NY)
        if allh[a, b] > 0 or dark[a, b] or mat[a, b]
    ]
    monthly = {
        m: [[int(c), int(n)] for c, n in zip(vc.index.tolist(), vc.tolist(), strict=True)]
        for m, g in dk.groupby("m")
        for vc in [g.c.value_counts()]
    }
    tot = {m: len(g) for m, g in dk.groupby("m")}
    # hotspots: most dark vessels, where most radar vessels there are dark (busy ports with AIS score low)
    hs = sorted(
        (
            (int(dark[a, b]), dark[a, b] / max(1, dark[a, b] + mat[a, b]), a, b)
            for a in range(NX)
            for b in range(NY)
            if dark[a, b] >= 50
        ),
        key=lambda r: -r[0] * r[1],
    )[:12]
    hot = [
        {
            "lon": round(B[0] + (a + 0.5) * G, 2),
            "lat": round(B[1] + (b + 0.5) * G, 2),
            "dark": n,
            "share": round(float(s), 2),
        }
        for n, s, a, b in hs
    ]
    land = (
        unary_union([shape(f["geometry"]) for f in json.loads(Path(LAND).read_text())["features"]])
        .intersection(box(*B))
        .simplify(0.03)
    )
    polys = [
        [[round(x, 2), round(y, 2)] for x, y in p.exterior.coords]
        for p in getattr(land, "geoms", [land])
        if p.area > 0.02
    ]
    Path(OUT).write_text(
        json.dumps(
            {
                "bbox": B,
                "grid": G,
                "nx": NX,
                "ny": NY,
                "cells": cells,
                "months": months,
                "monthly": monthly,
                "month_total": tot,
                "hot": hot,
                "land": polys,
                "totals": {
                    "dark": int(dark.sum()),
                    "matched": int(mat.sum()),
                    "ship_hours": round(float(allh.sum())),
                },
            },
            separators=(",", ":"),
        )
    )
    print(len(cells), "cells", len(months), "months", "dark", int(dark.sum()), "land", len(polys))
    print(hot[:5])


def main(argv: list[str] | None = None) -> None:
    build(*(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    main()

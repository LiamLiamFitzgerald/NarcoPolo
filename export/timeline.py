"""Weekly timeline for the Overview map (#415): unusual areas in past weeks, and a 4-week forecast.

Grid: ~11 x 10 km cells (0.1 deg lat x 0.15 deg lon). Counts: Sentinel-1 radar vessels with no AIS (GFW SAR, unmatched).
Past weeks: a cell is unusual in week w when its count is far above its normal, the normal being its rate per radar-pass
day over the 52 weeks before w (never later data) times the pass days in w; mid-p tail below ALPHA, at least MIN_COUNT.
Forecast: each cell's recent level (EWMA of weekly rates per pass day) times last year's seasonal index for the area,
times the expected pass days; likely range is the Poisson 5-95 % interval.

    python -m export.timeline RAW_DIR SNAPSHOT_IN SNAPSHOT_OUT
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

PAST, AHEAD = 12, 4
ALPHA, MIN_COUNT = 0.01, 3  # TODO(P7): config keys timeline.alpha / timeline.min_count once agreed
EWMA = 0.3  # TODO(P7): config key timeline.ewma_weight
DLAT, DLON = 0.1, 0.15


def _build(raw: Path, snap: dict) -> dict:
    sar = pd.read_parquet(raw / "gfw_sar.parquet", columns=["timestamp", "lon", "lat", "matched"])
    sar["ts"] = pd.to_datetime(sar.timestamp, utc=True).dt.tz_localize(None)
    sar["day"] = sar.ts.dt.normalize()
    sar["wk"] = sar.day - pd.to_timedelta(
        sar.day.dt.day_of_week, unit="D"
    )  # Monday of the ISO week
    dark = sar[~sar.matched.astype(bool)].copy()
    dark["i"] = np.floor(dark.lon / DLON).astype(int)
    dark["j"] = np.floor(dark.lat / DLAT).astype(int)
    weeks = pd.date_range(sar.wk.min(), sar.wk.max(), freq="7D")
    passdays = sar.groupby("wk").day.nunique().reindex(weeks, fill_value=0).astype(float)
    counts = (
        dark.groupby(["i", "j", "wk"])
        .size()
        .unstack("wk")
        .reindex(columns=weeks, fill_value=0)
        .fillna(0)
    )
    C = counts.to_numpy()  # cells x weeks
    pdays = passdays.to_numpy()
    cells = counts.index.to_list()
    centre = lambda c: (round((c[0] + 0.5) * DLON, 3), round((c[1] + 0.5) * DLAT, 3))
    W = len(weeks)

    out = []
    for w in range(W - PAST, W):  # past weeks: unusual cells, judged only on the 52 weeks before
        lo = max(0, w - 52)
        days_before = pdays[lo:w].sum()
        rate = C[:, lo:w].sum(1) / max(days_before, 1)
        mu = rate * pdays[w]
        c = C[:, w]
        p = poisson.sf(c, mu) + 0.5 * poisson.pmf(c, mu)
        hit = np.where((c >= MIN_COUNT) & (p < ALPHA))[0]
        out.append(
            {
                "id": weeks[w].strftime("%G-W%V"),
                "start": weeks[w].strftime("%Y-%m-%d"),
                "kind": "past",
                "pass_days": int(pdays[w]),
                "dark": int(c.sum()),
                "cells": [[*centre(cells[k]), int(c[k]), round(float(mu[k]), 2)] for k in hit],
            }
        )

    # forecast: recent level per pass day, seasonal index from the same weeks last year, expected pass days
    lvl = np.zeros(len(cells))
    for w in range(max(0, W - 26), W):
        if pdays[w] > 0:
            lvl = EWMA * (C[:, w] / pdays[w]) + (1 - EWMA) * lvl
    long = C[:, max(0, W - 52) : W].sum(1) / max(pdays[max(0, W - 52) : W].sum(), 1)
    area = C.sum(0) / np.maximum(pdays, 1)  # area-wide rate per pass day, by week
    year_mean = area[max(0, W - 52) : W].mean() or 1.0
    exp_days = pdays[W - 4 : W].mean()
    for h in range(1, AHEAD + 1):
        ly = W - 52 + h  # the same week last year, smoothed over +-1 week
        season = area[max(0, ly - 1) : ly + 2].mean() / year_mean if ly - 1 >= 0 else 1.0
        e = lvl * season * exp_days
        keep = np.where(
            e >= 0.3
        )[
            0
        ]  # cells likely to see at least one in about three weeks; the ratio marks those above normal
        keep = keep[np.argsort(-e[keep])][:150]
        start = weeks[-1] + pd.Timedelta(days=7 * h)
        out.append(
            {
                "id": start.strftime("%G-W%V"),
                "start": start.strftime("%Y-%m-%d"),
                "kind": "forecast",
                "season": round(float(season), 2),
                "expected_dark": round(float(e.sum()), 1),
                "cells": [
                    [
                        *centre(cells[k]),
                        round(float(e[k]), 2),
                        int(poisson.ppf(0.05, e[k])),
                        int(poisson.ppf(0.95, e[k])),
                        round(float(e[k] / max(long[k] * exp_days, 1e-9)), 1),
                    ]
                    for k in keep
                ],
            }
        )
    return {"grid": [DLON, DLAT], "weeks": out, "alpha": ALPHA, "min_count": MIN_COUNT}


def main(argv: list[str] | None = None) -> None:
    """RAW_DIR SNAPSHOT_IN SNAPSHOT_OUT: write cells.timeline into a copy of the snapshot."""
    a = sys.argv[1:] if argv is None else argv
    raw, src, dst = Path(a[0]), Path(a[1]), Path(a[2])
    snap = json.loads(src.read_text())
    snap["cells"]["timeline"] = _build(raw, snap)
    dst.write_text(json.dumps(snap, separators=(",", ":")))
    for w in snap["cells"]["timeline"]["weeks"]:
        print(w["id"], w["kind"], len(w["cells"]), "cells", w.get("dark", w.get("expected_dark")))


if __name__ == "__main__":
    main()

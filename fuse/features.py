"""Weekly agent scores per 2 km cell (docs/learning.md R3): one definition shared by the trainer (validate/train.py)
and the site model in fuse, so the model scores the features it was fitted on."""

import numpy as np
import pandas as pd

from core import stats
from core.observed import Observed
from fuse._common import PARAMS

AGENTS = ("oe", "midp", "gi", "cusum")  # R3: `link` is site-level only and enters through p_comb


def _midp(c, mu, phi) -> np.ndarray:
    """-log10 of the upper mid-p (core.stats.tail_pmid: NB with variance phi x mu, soft counts interpolated, A6)."""
    p = stats.tail_pmid(c, mu, phi)
    return -np.log10(np.clip(p, np.finfo(float).tiny, 1))


def weekly_scores(obs: pd.DataFrame, exp: pd.DataFrame) -> pd.DataFrame:
    """Weekly agent scores per fine cell from its observed rows only (exposure > 0; principle 4): a cell-week
    with no exposure has no row, never a zero. Weeks are the detectors' ISO weeks (Monday to Sunday); `date` is
    the week's last day, the Sunday, so Split.train (date < cutoff) keeps only weeks that end before the cutoff.
    Every statistic is core.stats with P6's config, as in detectors.scores, on the weekly sums of count and mu;
    the weekly phi is the largest daily phi of the cell-week, as in fuse.fisheries (a heavier tail, never a
    lighter one). The CUSUM resets at p6.cusum_h_week, not the daily cusum_h (see config.yaml, #438)."""
    seen = Observed(obs).observed_rows()
    seen = seen[seen["level"] == 2000]
    exp = exp[
        exp["fold"] == 0
    ]  # the live forecast only, as detectors uses it (#172, #198): NA is not live
    key = ["cell_id", "date", "event_type"]
    m = seen.merge(exp[[*key, "mu", "phi"]], on=key)
    m["date"] = pd.to_datetime(m["date"]).dt.to_period("W-SUN").dt.end_time.dt.normalize()
    w = m.groupby(["cell_id", "date"], as_index=False).agg(
        count=("count", "sum"), mu=("mu", "sum"), phi=("phi", "max")
    )
    w = w.sort_values(["cell_id", "date"], ignore_index=True)
    c, mu, phi = (w[k].to_numpy(float) for k in ("count", "mu", "phi"))
    w["oe"] = np.log((c + 0.5) / (mu + 0.5))
    w["midp"] = _midp(c, mu, phi)
    cus = np.zeros(len(w))
    rho, h = PARAMS["cusum_rho"], PARAMS["cusum_h_week"]
    for idx in w.groupby("cell_id").indices.values():
        # rows are in date order within a cell; unobserved weeks have no row
        cus[idx] = stats.cusum(c[idx], mu[idx], phi[idx], rho, h)
    w["cusum"] = cus
    gi = np.zeros(len(w))
    for idx in w.groupby("date").indices.values():
        gi[idx] = stats.gi_star(c[idx], mu[idx], w["cell_id"].to_numpy()[idx], PARAMS["gi_band_m"])
    w["gi"] = gi
    return w.drop(columns="phi")


def site_features(
    sites: pd.DataFrame, observed: pd.DataFrame, expected: pd.DataFrame, T
) -> pd.DataFrame:
    """AGENTS columns per site (site_id = cell_id, A2): the site's latest observed week up to T's week. A site
    whose cell has no observed week up to T gets NaN, never zero (principle 4)."""
    w = weekly_scores(observed, expected)
    if T is not None:
        t = pd.Timestamp(T)
        w = w[w["date"] <= (t + pd.Timedelta(days=6 - t.day_of_week)).normalize()]
    last = w.sort_values("date").groupby("cell_id").tail(1).set_index("cell_id")
    return last.reindex(sites["site_id"])[list(AGENTS)].set_axis(sites.index)

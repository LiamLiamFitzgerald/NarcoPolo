"""The shared count statistics (#424): negative-binomial tail, mid-p, Benjamini-Hochberg, Poisson CUSUM and Getis-Ord
Gi*. One copy, so the detectors, the trainer, the simulator and validation compute the same thing. No defaults from
config here: callers pass q, rho, h and band_m (P6's live in detectors._common.PARAMS)."""

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

from core.grid import neighbours


def nb_sf(c, mu, phi) -> np.ndarray:
    """P(X > c) for integer c; X has mean mu, variance phi * mu: negative binomial with n = mu / (phi - 1),
    p = 1 / phi, or Poisson where phi <= 1 or mu <= 0 (mu = 0: X is 0 for sure, whatever phi says)."""
    c, mu, phi = np.broadcast_arrays(*(np.asarray(a, float) for a in (c, mu, phi)))
    pois = (phi <= 1) | (mu <= 0)
    out = np.asarray(stats.poisson.sf(c, mu), float)
    nb = ~pois
    out[nb] = stats.nbinom.sf(c[nb], mu[nb] / (phi[nb] - 1), 1 / phi[nb])
    return out


def _pmid_int(c: np.ndarray, mu: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """P(X > c) + P(X = c) / 2 for integer c, X as in nb_sf; P(X = c) = P(X > c - 1) - P(X > c)."""
    above = nb_sf(c, mu, phi)
    return 0.5 * (above + nb_sf(c - 1, mu, phi))


def tail_pmid(C, mu, phi) -> np.ndarray:
    """Mid-p tail value; a soft count is interpolated between floor(C) and ceil(C), never rounded (A6)."""
    C, mu, phi = np.broadcast_arrays(*(np.asarray(a, float) for a in (C, mu, phi)))
    lo, frac = np.floor(C), C - np.floor(C)
    return (1 - frac) * _pmid_int(lo, mu, phi) + frac * _pmid_int(lo + 1, mu, phi)


def bh(p, q: float) -> np.ndarray:
    """Benjamini-Hochberg flags at level q. Call it once over the whole family, never per day or per cell."""
    p = np.asarray(p, float)
    return multipletests(p, alpha=q, method="fdr_bh")[0] if len(p) else np.zeros(0, bool)


def cusum(C, mu, phi, rho: float, h: float) -> np.ndarray:
    """Poisson likelihood-ratio CUSUM over one series in date order (A1). NaN C = unobserved day: S stays as it
    was. Returns S each day before any reset; S restarts at 0 after it exceeds h. The increment is divided by
    max(phi, 1) (D2): a quasi-likelihood ratio, so overdispersed counts climb slower, and underdispersed ones
    (phi < 1) are never made more alarming."""
    C, mu, phi = (np.asarray(a, float) for a in (C, mu, phi))
    inc = (C * np.log(rho) - (rho - 1) * mu) / np.maximum(phi, 1)
    out, S = np.empty(len(C)), 0.0
    for d, x in enumerate(inc):
        if not np.isnan(x):
            S = max(0.0, S + x)
        out[d] = S
        if S > h:
            S = 0.0
    return out


def gi_star(C_week, mu_week, cells, band_m: float) -> np.ndarray:
    """Getis-Ord Gi* z (Ord & Getis 1995) of y = (C + 0.5) / (mu + 0.5) for one week's observed cells; binary
    DistanceBand weights, self included. Our own code, not esda (not a dependency): the same analytic z as
    esda.G_Local(star=True).Zs, which is unchanged by row-standardising the weights. We keep the z, not a
    permutation p, so there is no permutation count or seed (D6)."""
    y = (np.asarray(C_week, float) + 0.5) / (np.asarray(mu_week, float) + 0.5)
    cells = list(cells)
    n = len(cells)
    idx = {c: i for i, c in enumerate(cells)}
    nbrs = neighbours(cells, band_m)
    W = np.array([1 + len(nbrs[c]) for c in cells], float)  # w_ii = 1 (star)
    local = y + np.array([y[[idx[j] for j in nbrs[c]]].sum() for c in cells])
    s = y.std()
    den = s * np.sqrt((n * W - W**2) / max(n - 1, 1))  # binary weights: sum w^2 = W
    num = local - y.mean() * W
    return np.divide(num, den, out=np.zeros(n), where=den > 0)

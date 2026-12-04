"""Known-answer tests for the shared count statistics (#424; moved from detectors/tests/test_scores.py)."""

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from core import io
from core.config import load
from core.grid import cell_id, centroid
from core.stats import bh, cusum, gi_star, nb_sf, tail_pmid

P6 = load(io.CONFIG_PATH)[0]["p6"]  # q, rho, h and band_m as the detectors use them


def test_nb_sf_is_poisson_or_negative_binomial_with_mean_mu_and_variance_phi_mu():
    c, mu = np.array([0.0, 2.0, 5.0]), np.array([0.5, 2.0, 3.0])
    assert np.allclose(nb_sf(c, mu, np.ones(3)), stats.poisson.sf(c, mu))
    assert np.allclose(nb_sf(c, mu, np.full(3, 0.5)), stats.poisson.sf(c, mu))  # phi <= 1: Poisson
    # phi = 2, mu = 2: n = 2, p = 1/2, P(X = k) = (k + 1) / 2^(k + 2); P(X > 0) = 1 - 1/4
    assert nb_sf([0.0], [2.0], [2.0])[0] == pytest.approx(0.75)
    assert nb_sf([1.0], [2.0], [2.0])[0] == pytest.approx(0.75 - 2 / 8)
    assert nb_sf([0.0, 0.0], [0.0, 0.0], [1.0, 3.0]).tolist() == [
        0.0,
        0.0,
    ]  # mu = 0: X = 0 for sure


def test_tail_pmid_matches_scipy_for_integer_counts():
    C, mu = np.array([0.0, 1.0, 3.0, 7.0]), np.array([0.5, 1.2, 2.0, 3.0])
    pois = stats.poisson.sf(C, mu) + 0.5 * stats.poisson.pmf(C, mu)
    assert np.allclose(tail_pmid(C, mu, np.ones(4)), pois)
    assert np.allclose(tail_pmid(C, mu, np.full(4, 0.4)), pois)  # phi <= 1: Poisson
    phi = np.full(4, 2.5)
    n, p = mu / (phi - 1), 1 / phi
    assert np.allclose(stats.nbinom.mean(n, p), mu) and np.allclose(
        stats.nbinom.var(n, p), phi * mu
    )
    assert np.allclose(
        tail_pmid(C, mu, phi), stats.nbinom.sf(C, n, p) + 0.5 * stats.nbinom.pmf(C, n, p)
    )


def test_tail_pmid_soft_counts_interpolate_not_round():
    mu, phi = np.full(3, 0.3), np.array([1.0, 1.0, 3.0])
    lo = tail_pmid(np.zeros(3), mu, phi)
    hi = tail_pmid(np.ones(3), mu, phi)
    mid = tail_pmid(np.full(3, 0.4), mu, phi)
    assert np.all((mid < lo) & (mid > hi))  # 0.4 boats is weak evidence, not 0 boats
    assert np.allclose(mid, 0.6 * lo + 0.4 * hi)
    assert tail_pmid([0.0, 1.0], [0.0, 0.0], [1.0, 2.0]).tolist() == [0.5, 0.0]  # mu = 0 is defined


def test_bh_keeps_false_discovery_share_below_q():
    q = P6["fdr_q"]
    fdp = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        truth = np.zeros(2000, bool)
        truth[:100] = True
        p = np.where(truth, rng.beta(0.05, 20, truth.size), rng.uniform(size=truth.size))
        flags = bh(p, q)
        assert flags[truth].mean() > 0.5  # it does find the signals
        fdp.append((flags & ~truth).sum() / max(flags.sum(), 1))
    assert np.mean(fdp) <= q
    p = np.random.default_rng(0).uniform(size=50) ** 3
    assert np.array_equal(bh(p, q), multipletests(p, alpha=q, method="fdr_bh")[0])
    assert bh([], q).tolist() == []


def _block(n=12):
    return [cell_id(ix, iy, 2000) for ix in range(n) for iy in range(n)]


def test_gi_star_peaks_on_planted_cluster_and_is_deterministic():
    cells = _block()
    rng = np.random.default_rng(1)
    mu = np.full(len(cells), 1.0)
    C = rng.poisson(mu).astype(float)
    planted = [cell_id(ix, iy, 2000) for ix in (5, 6, 7) for iy in (5, 6, 7)]
    C[[cells.index(c) for c in planted]] += 6
    z = gi_star(C, mu, cells, P6["gi_band_m"])
    assert cells[int(np.argmax(z))] in planted
    assert cells[int(np.argmax(z))] == cell_id(6, 6, 2000)  # centre has the most busy neighbours
    assert np.array_equal(z, gi_star(C, mu, cells, P6["gi_band_m"]))
    assert np.all(
        np.isfinite(gi_star(np.zeros(4), np.ones(4), cells[:4], P6["gi_band_m"]))
    )  # flat week: z = 0, not NaN


def _gi_star_textbook(y, cells, band_m, row_standardise):
    """Ord & Getis (1995) Gi*, written the way esda.G_Local(star=True) computes Zs: a dense weight matrix with
    w_ii = 1, optionally row-standardised (esda's default transform 'R'), z = (G - E[G]) / sqrt(V[G])."""
    xy = np.array([centroid(c) for c in cells])
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    w = (d <= band_m).astype(float)  # includes the diagonal (star)
    if row_standardise:
        w /= w.sum(axis=1, keepdims=True)
    n, W, S1 = len(y), w.sum(axis=1), (w**2).sum(axis=1)
    G = w @ y / y.sum()
    EG = W / n
    s2 = (y**2).sum() / n - y.mean() ** 2
    VG = (n * S1 - W**2) / (n - 1) * s2 / y.sum() ** 2
    return (G - EG) / np.sqrt(VG)


def test_gi_star_matches_the_textbook_formula_on_an_irregular_grid():
    # D6: an irregular set of observed cells (holes, an edge, an isolated cell), so neighbour counts differ
    rng = np.random.default_rng(3)
    cells = [c for c in _block(7) if rng.uniform() < 0.7] + [cell_id(20, 20, 2000)]
    C, mu = rng.poisson(2.0, len(cells)).astype(float), rng.uniform(0.5, 3, len(cells))
    y = (C + 0.5) / (mu + 0.5)
    z = gi_star(C, mu, cells, band_m=2900)
    for rs in (False, True):  # binary or row-standardised weights give the same z
        assert np.allclose(z, _gi_star_textbook(y, cells, 2900, rs))


def test_gi_star_matches_esda_when_installed():
    esda, libpysal = pytest.importorskip("esda"), pytest.importorskip("libpysal")
    rng = np.random.default_rng(4)
    cells = [c for c in _block(6) if rng.uniform() < 0.8]
    C, mu = rng.poisson(2.0, len(cells)).astype(float), rng.uniform(0.5, 3, len(cells))
    w = libpysal.weights.DistanceBand(
        np.array([centroid(c) for c in cells]), threshold=2900, silence_warnings=True
    )
    g = esda.G_Local((C + 0.5) / (mu + 0.5), w, star=True, permutations=0)
    assert np.allclose(gi_star(C, mu, cells, band_m=2900), g.Zs)


def test_cusum_alarms_on_planted_build_up_and_unobserved_days_leave_s_unchanged():
    rho, h = P6["cusum_rho"], P6["cusum_h"]
    mu = np.full(20, 1.0)
    C = np.where(np.arange(20) >= 10, rho * mu, mu)  # rate doubles from day 10
    S = cusum(C, mu, np.ones(20), rho, h)
    assert S[:10].max() <= h and S[10:].max() > h
    S = cusum([5.0, np.nan, np.nan, 0.0], [1.0, 1.0, 1.0, 1.0], [1.0] * 4, rho, 10)
    assert S[1] == S[2] == S[0]
    assert S[3] == S[0] - (rho - 1)  # C = 0 subtracts (rho - 1) mu
    assert cusum([2.0, 2.0], [1.0, 1.0], [4.0, 4.0], rho, 10)[0] == pytest.approx(
        (2 * np.log(rho) - 1) / 4
    )

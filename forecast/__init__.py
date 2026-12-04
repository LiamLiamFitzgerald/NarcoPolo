"""P5 forecast: expected counts mu per cell, date and event type, plus dispersion and intervals.

Every function works on one event type at a time. Frames carry cell_id, date, count, exposure.
Fits take a Split and the caller's split.train(frame); they raise on any row at or after the
cutoff, so look-ahead fails loudly instead of quietly improving the backtest (principle 6).
"""

import gc
import json
import logging
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from core.config import load
from core.grid import COARSE, FINE, parent
from core.io import (
    CONFIG_PATH,
    ROOT,
    read_cells,
    read_provenance,
    read_snapshot,
    read_stage,
    write_stage,
)
from core.split import Split, folds

_ID = ["cell_id", "date"]
log = logging.getLogger(__name__)


def _decayed_sums(split: Split, train: pd.DataFrame, delta: float) -> pd.DataFrame:
    """S_C and S_E per cell as they stand after cutoff - 1 day; unobserved days add 0 to both."""
    split.assert_train(train)
    age = (pd.Timestamp(split.cutoff) - pd.Timedelta(days=1) - train["date"]).dt.days
    w = delta**age
    sums = train.assign(s_c=train["count"] * w, s_e=train["exposure"] * w)
    return sums.groupby("cell_id")[["s_c", "s_e"]].sum()


def ewma(
    split: Split,
    train2: pd.DataFrame,
    train10: pd.DataFrame,
    target2: pd.DataFrame,
    delta: float,
    min_se: float,
) -> pd.Series:
    """Exposure-aware EWMA frozen at the cutoff (A7): mu = r_hat x E for each target row.

    Rates are shrunk towards the level above with min_se units of prior exposure (P5 rule for #58,
    DECISIONS.md): r_cell = (S_C + min_se x r_parent) / (S_E + min_se), and the 10 km parent the
    same way towards the region. A thinly seen cell sits near its parent, as the spec intends,
    and a cell with no events yet gets a small rate instead of 0 (which made deviance infinite).
    """
    fine = _decayed_sums(split, train2, delta)
    coarse = _decayed_sums(split, train10, delta)
    region_rate = coarse["s_c"].sum() / coarse["s_e"].sum()
    coarse_rate = _shrink(coarse["s_c"], coarse["s_e"], region_rate, min_se)

    up = _parents(target2["cell_id"]).map(coarse_rate).fillna(region_rate)
    s_c = target2["cell_id"].map(fine["s_c"]).fillna(0.0)
    s_e = target2["cell_id"].map(fine["s_e"]).fillna(0.0)
    return _shrink(s_c, s_e, up, min_se) * target2["exposure"]


def _shrink(s_c: pd.Series, s_e: pd.Series, prior_rate: Any, k: float) -> pd.Series:
    """Rate with k units of prior exposure at prior_rate (a gamma-Poisson posterior mean)."""
    return (s_c + k * prior_rate) / (s_e + k)


def _ewma_phi(
    split: Split, train2: pd.DataFrame, train10: pd.DataFrame, delta: float, min_se: float
) -> float:
    """EWMA dispersion: Pearson X^2 / n of its cutoff rates on its own training rows with E > 0 (D8, #175).

    The same measure as the GLM's scale="X2", with n for df (the EWMA has no fitted coefficients). The
    rates are the ones frozen at the cutoff, so a rate that drifted over the history adds to phi: it is
    variation the forecast doesn't follow. Detectors divide by max(phi, 1), so this is always finite;
    with no observed rows (or no events anywhere, so mu = 0) there is nothing to measure and it is 1.
    """
    seen = train2[train2["exposure"] > 0]
    mu = ewma(split, train2, train10, seen, delta, min_se)
    ok = mu > 0
    if not ok.any():
        return 1.0
    return float(((seen["count"][ok] - mu[ok]) ** 2 / mu[ok]).sum() / int(ok.sum()))


def design_matrix(cells: pd.DataFrame, dates: pd.DatetimeIndex, event_type: str) -> pd.DataFrame:
    """Covariates per (cell, date) from reference/layers.gpkg cells (one level at a time).

    inshore_frac NaN (no map) gets a missing flag and 0 in the value column, per the spec.
    Seasonal terms only for slowdowns: 90 days of radar can't estimate a season. static_frac is not a
    covariate (#156): it separated the data (fully static cells never have events) and the fits did not converge.
    """
    c = cells.assign(
        intercept=1.0,
        inshore_missing=cells["inshore_frac"].isna().astype(float),
        inshore=cells["inshore_frac"].fillna(0.0),
        lane=cells["lane"].astype(float),
        log_dist_coast=np.log(cells["dist_coast_m"]),
    )
    cols = [
        "intercept",
        "inshore",
        "inshore_missing",
        "lane",
        "log_dist_coast",
    ]  # no static_frac (#156): masking already removes static areas from detection, and the term separates
    X = c[["cell_id", *cols]].merge(pd.DataFrame({"date": dates}), how="cross")
    if event_type == "slowdown":
        angle = 2 * np.pi * X["date"].dt.day_of_year / 365
        X = X.assign(season_sin=np.sin(angle), season_cos=np.cos(angle))
    return X


def _parents(cell_ids: pd.Series) -> pd.Series:
    """10 km parent per row, computing each distinct cell's parent once (hundreds, not 700k)."""
    unique = pd.unique(cell_ids)
    return cell_ids.map(dict(zip(unique, map(parent, unique))))


def _xb(beta: pd.Series, rows: pd.DataFrame) -> pd.Series:
    return rows[beta.index].to_numpy() @ beta.to_numpy()


def _fit_rows(
    split: Split, train2: pd.DataFrame, X2: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    """Training rows with E > 0 and known covariates, and the columns that can be fitted.

    train2 carries X2's columns already: forecast_all joins them once, not in every fold.
    """
    split.assert_train(train2)
    rows = train2[train2["exposure"] > 0]
    cols = [c for c in X2.columns if c not in _ID]
    rows = rows.dropna(subset=cols)
    # a column with no variation in training (e.g. no missing inshore anywhere) can't be fitted
    return rows, [c for c in cols if c == "intercept" or rows[c].nunique() > 1]


def _fit(
    split: Split, train2: pd.DataFrame, X2: pd.DataFrame
) -> tuple[pd.Series, float, pd.DataFrame]:
    """Quasi-Poisson GLM on 2 km rows with E > 0, offset log E (#58): (beta, phi, the rows it was fitted on).

    Empirical Bayes needs the rows again.

    Always a cold start: warm-starting from the previous fold changed mu by up to 21% on the
    simulator (some fits are sensitive to the starting point), so it was tried and dropped.
    """
    rows, cols = _fit_rows(split, train2, X2)
    # Each IRLS step leaves ~400 MB of cyclic garbage on ~700k rows; few Python objects are made, so the default
    # collector never runs mid-fit and memory passed 6 GB. Collect every generation often while fitting only.
    old = gc.get_threshold()
    gc.set_threshold(100, 1, 1)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = sm.GLM(
                rows["count"].to_numpy(),
                rows[cols].to_numpy(),
                family=sm.families.Poisson(),
                offset=np.log(rows["exposure"].to_numpy()),
            ).fit(scale="X2")
    finally:
        gc.set_threshold(*old)
        gc.collect()
    # e.g. a covariate whose cells never have events (fully static cells): its coefficient runs off towards
    # -inf; say so rather than use an unconverged fit silently (#156), in one line, not a warning traceback
    _log_fit("GLM", split, caught, bool(res.converged), f"{len(rows)} rows, columns {cols}")
    return pd.Series(res.params, index=cols), float(res.scale), rows


def _log_fit(
    name: str, split: Split, caught: list[warnings.WarningMessage], converged: bool, what: str
) -> None:
    """One log line per fit and cutoff for non-convergence or statsmodels warnings, not tracebacks."""
    kinds = sorted({w.category.__name__ for w in caught})
    if converged and not kinds:
        return
    state = "converged" if converged else "did not converge"
    log.warning(
        "forecast: %s %s for cutoff %s (%s); warnings: %s",
        name,
        state,
        split.cutoff,
        what,
        ", ".join(kinds) or "none",
    )


def empirical_bayes(O: pd.Series, M: pd.Series) -> pd.Series:
    """Shrunk multiplier per 10 km cell: (a + O) / (a + M); 1 everywhere if there's no extra variation."""
    denom = ((O - M) ** 2 - M).sum()
    if denom <= 0:
        return pd.Series(1.0, index=O.index)
    a = (M**2).sum() / denom
    return (a + O) / (a + M)


def nb2_alpha(split: Split, train2: pd.DataFrame, X2: pd.DataFrame) -> float:
    """NB2 fit on the same rows as the GLM, as a check: variance = mu + alpha x mu^2.

    alpha near 0 agrees with phi near 1; a large alpha alongside phi near 1 means they disagree.
    """
    rows, cols = _fit_rows(split, train2, X2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")  # e.g. HessianInversionWarning: logged below in one line
        res = sm.NegativeBinomial(rows["count"], rows[cols], offset=np.log(rows["exposure"])).fit(
            disp=0
        )
    alpha = float(res.params["alpha"])
    converged = bool(res.mle_retvals.get("converged", True))
    _log_fit("NB2 check", split, caught, converged, f"alpha {alpha:.3g}")
    return alpha


def predict_glm(beta: pd.Series, theta: pd.Series, rows2: pd.DataFrame) -> pd.Series:
    """mu = E x exp(x beta, fine cell's own covariates) x theta of its 10 km parent.

    A row with a missing covariate gets mu = NaN: unknown, never filled with zero. A 10 km cell with no
    training rows has no theta; it gets 1 (the prior mean, so mu is the GLM's own), logged with how many rows.
    """
    t = _parents(rows2["cell_id"]).map(theta)
    if (n := int(t.isna().sum())) > 0:
        log.warning(
            "forecast: %d target rows have no 10 km theta (parent unseen in training); using 1", n
        )
    t = t.fillna(1.0)
    return rows2["exposure"] * np.exp(_xb(beta, rows2)) * t


def glm_mu(
    split: Split,
    train2: pd.DataFrame,
    target2: pd.DataFrame,
    X2: pd.DataFrame,
) -> tuple[pd.Series, float]:
    """Fit on 2 km, shrink per 10 km cell, predict the 2 km target rows. Returns (mu, phi)."""
    # O and M over the fit's own rows: a row with an unknown covariate has no M, so no O either
    beta, phi, seen = _fit(split, train2, X2)
    seen = seen.assign(m=seen["exposure"] * np.exp(_xb(beta, seen)))
    # O and M per 10 km cell, summed over its 2 km children
    totals = seen.groupby(_parents(seen["cell_id"]))[["count", "m"]].sum()
    theta = empirical_bayes(totals["count"], totals["m"])
    return predict_glm(beta, theta, target2).set_axis(target2.index), phi


def nb_interval(mu: pd.Series, phi: float, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Central interval from a negative binomial with variance phi x mu; Poisson if phi <= 1."""
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    m = np.asarray(mu, dtype=float)
    if phi > 1:
        dist = stats.nbinom(np.maximum(m, 1e-12) / (phi - 1), 1 / phi)
    else:
        dist = stats.poisson(m)
    lo, hi = dist.ppf(lo_q), dist.ppf(hi_q)
    zero = m == 0
    return np.where(zero, 0.0, lo), np.where(zero, 0.0, hi)


def _pit_coverage(count: Any, mu: Any, phi: float, level: float) -> float:
    """Interval coverage from the nonrandomised PIT (Czado, Gneiting & Held 2009), D7 (#175).

    "count in [lo, hi]" can't drop below P(0) for any interval holding 0, about 0.99 at small mu;
    this measure is exactly `level` when mu and phi are right, whatever mu is.
    """
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    c, m = np.asarray(count, dtype=float), np.asarray(mu, dtype=float)
    if phi > 1:  # same choice as nb_interval
        dist = stats.nbinom(np.maximum(m, 1e-12) / (phi - 1), 1 / phi)
    else:
        dist = stats.poisson(m)
    # shortcut: soft counts floored by scipy cdf (C=0.75 scores as 0), fine while p is near 0 or 1
    a, b = dist.cdf(c - 1), dist.cdf(c)
    inside = np.clip(b, lo_q, hi_q) - np.clip(a, lo_q, hi_q)
    return float(np.mean(inside / np.maximum(b - a, np.finfo(float).tiny)))


def poisson_deviance(C: pd.Series, mu: pd.Series) -> float:
    """Mean Poisson deviance; soft counts allowed. A C = 0 row contributes 2 mu."""
    c, m = np.asarray(C, dtype=float), np.asarray(mu, dtype=float)
    pos = c > 0
    log_ratio = np.log(np.where(pos, c, 1.0) / np.where(pos, m, 1.0))
    term = np.where(pos, c * log_ratio, 0.0) - (c - m)
    return float(np.mean(2 * term))


EXPECTED_COLUMNS = [
    "cell_id",
    "date",
    "event_type",
    "mu",
    "phi",
    "lo90",
    "hi90",
    "model",
    "fold",
]


def expected_rows(
    model: str,
    split: Split,
    fold: int,
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    delta: float,
    min_se: float,
    level: float,
    glm: tuple[pd.Series, float] | None = None,
) -> pd.DataFrame:
    """Expected rows for split.test of the 2 km frame, fitted on split.train only.

    frames = (fine, coarse, X2) for one event type. Each model brings its own phi from its own
    training rows (Pearson X^2): the GLM's scale, or _ewma_phi for the EWMA (D8, #175).
    glm: this fold's (mu, phi) from glm_mu if already computed, so it isn't fitted twice.
    """
    f2, f10, X2 = frames
    target = split.test(f2)
    if model == "ewma":
        train2, train10 = split.train(f2), split.train(f10)
        mu = ewma(split, train2, train10, target, delta, min_se)
        phi = _ewma_phi(split, train2, train10, delta, min_se)
    elif model == "glm":
        mu, phi = glm or glm_mu(split, split.train(f2), target, X2)
    else:
        raise ValueError(f"unknown model {model!r}")
    lo, hi = nb_interval(mu, phi, level)
    out = target[["cell_id", "date", "event_type"]].assign(
        mu=mu, phi=phi, lo90=lo, hi90=hi, model=model, fold=fold
    )
    return out[EXPECTED_COLUMNS].reset_index(drop=True)


def evaluation_split(T: pd.Timestamp) -> Split:
    """The scored window: Monday of the ISO week 3 weeks before T's week, up to T (22-28 days).

    No embargo: the production fit uses every day before the window and none inside it.
    """
    start = T.normalize() - pd.Timedelta(days=T.weekday() + 21)
    return Split(start.date(), embargo_days=0, test_days=(T.normalize() - start).days + 1)


def forecast_window(
    model: str,
    T: pd.Timestamp,
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    delta: float,
    min_se: float,
    level: float,
) -> pd.DataFrame:
    """Production rows (fold = 0) for the evaluation window, fitted only on days before it."""
    return expected_rows(model, evaluation_split(T), 0, frames, delta, min_se, level)


def _live_splits(T: pd.Timestamp, days: int, block_days: int) -> list[Split]:
    """Fold 0's fits (#269): the evaluation window, then block_days blocks back to T - days + 1.

    Each block is its own Split with no embargo, like the evaluation window: fitted on every day before
    the block and none inside it, so no live mu comes from a fit that saw its date (principle 6).
    The blocks don't overlap, so each date is in exactly one; the oldest may be shorter.
    """
    window = evaluation_split(T)
    first = T.normalize() - pd.Timedelta(days=days - 1)
    out, start = [window], pd.Timestamp(window.cutoff)
    while start > first:
        lo = max(start - pd.Timedelta(days=block_days), first)
        out.append(Split(lo.date(), embargo_days=0, test_days=(start - lo).days))
        start = lo
    return out


def _live_rows(
    model: str,
    splits: list[Split],
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    params: tuple[float, float, float],
) -> pd.DataFrame:
    """fold 0 rows for every live block. A block with no observed day before it has nothing to fit, so it
    gets no rows: its mu is unknown, never 0, and forecast/expected's mu can't be NaN (core/schemas), so a
    missing row is how "unknown" is written; detectors join on the rows that exist."""
    out = [
        expected_rows(model, s, 0, frames, *params)
        for s in splits
        if (s.train(frames[0])["exposure"] > 0).any()
    ]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=EXPECTED_COLUMNS)


def choose_baseline(
    event_type: str,
    skills: dict[str, pd.DataFrame],
    decisions: str | None,
    when: str,
    margin: float = 0.0,
) -> str:
    """Keep the model with the higher mean backtest skill and append the choice to DECISIONS.md.

    Refuses to choose on NaN or infinite skill, or on no folds, so a broken backtest can't be recorded
    as a win. margin: how much more mean skill another model needs than the EWMA (the spec's "build
    first" baseline) to replace it; 0 is the spec's plain "higher mean skill".
    decisions=None records nothing (simulator runs); a choice equal to the last one P5 recorded
    for this event type isn't written again, so repeated runs don't fill the log.
    """
    means = {name: t["skill"].mean() for name, t in skills.items()}
    bad = [n for n, t in skills.items() if t.empty or not np.isfinite(t["skill"]).all()]
    if bad:
        raise ValueError(f"non-finite or no backtest skill for {bad}; not choosing a baseline")
    best = max(means, key=means.__getitem__)
    if "ewma" in means and best != "ewma" and means[best] - means["ewma"] <= margin:
        best = "ewma"
    ranges = "; ".join(
        f"{n}: mean {means[n]:.3f}, range {t['skill'].min():.3f} to {t['skill'].max():.3f}"
        for n, t in skills.items()
    )
    if decisions is None or _last_choice(decisions, event_type) == best:
        return best
    with open(decisions, "a", encoding="utf-8") as f:
        # DECISIONS.md format: YYYY-MM-DD HH:MM · who · decision · why
        f.write(f"{when} · P5 · {_TAG}{event_type}: {best} · walk-forward skill {ranges}\n")
    return best


_TAG = "baseline for "


def _last_choice(decisions: str, event_type: str) -> str | None:
    """The model in the last line P5 wrote for this event type, if any."""
    mark = f" · P5 · {_TAG}{event_type}: "
    path = Path(decisions)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    last = [ln for ln in lines if mark in ln][-1:]
    return last[0].split(mark)[1].split(" · ")[0] if last else None


def backtest(
    frame2: pd.DataFrame,
    folds: list[Split],
    model: Callable[[Split], pd.Series],
    prior_exposure: float,
) -> pd.DataFrame:
    """Walk-forward skill per fold: 1 - D_model / D_flat on observed test rows (E > 0).

    model(split) returns mu for split.test(frame2). Flat = each cell's training-average rate x E,
    shrunk towards the region rate with the same prior exposure as the EWMA, so neither side
    gets an infinite deviance from a rate of exactly 0 (#58).
    A fold with no observed test rows (no calm pass that week) has no skill and is left out.
    """
    out = []
    for k, split in enumerate(folds, start=1):
        test = split.test(frame2)
        mu = model(split)
        keep = test["exposure"] > 0
        if not keep.any():
            continue
        train = split.train(frame2)
        sums = train.groupby("cell_id")[["count", "exposure"]].sum()
        region = sums["count"].sum() / sums["exposure"].sum()
        cell_rate = _shrink(sums["count"], sums["exposure"], region, prior_exposure)
        flat = test["cell_id"].map(cell_rate).fillna(region) * test["exposure"]
        d_model = poisson_deviance(test["count"][keep], mu[keep])
        d_flat = poisson_deviance(test["count"][keep], flat[keep])
        out.append({"fold": k, "skill": 1 - d_model / d_flat})
    return pd.DataFrame(out)


def _fold_model(
    name: str,
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    fs: list[Split],
    params: tuple[float, float, float],
    store: dict[tuple[str, int], pd.DataFrame],
    glm_fits: dict[int, tuple[pd.Series, float]],
) -> Callable[[Split], pd.Series]:
    """A backtest model that keeps each fold's expected rows and GLM fit, so each is made once."""

    def predict(split: Split) -> pd.Series:
        fold = fs.index(split) + 1
        if name == "glm" and fold not in glm_fits:
            f2, _, X2 = frames
            glm_fits[fold] = glm_mu(split, split.train(f2), split.test(f2), X2)
        rows = expected_rows(name, split, fold, frames, *params, glm=glm_fits.get(fold))
        store[(name, fold)] = rows
        return rows["mu"].set_axis(split.test(frames[0]).index)

    return predict


def forecast_all(
    observed: pd.DataFrame,
    cells: pd.DataFrame,
    T: pd.Timestamp,
    cfg: Mapping[str, Any],
    decisions: str | None,
    when: str,
    baseline: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The whole forecast stage for both event types. Returns (expected rows, report).

    expected: fold 0 plus every backtest fold, all from the chosen model. fold 0 is the live forecast for
    T - radar_history_days + 1 .. T (#269): the evaluation window plus weekly blocks before it, each fitted
    only on days before its block; a block with no observed day before it has no rows (unknown).
    report: per type and model, backtest skill mean/min/max over all folds, the same over the folds
    the choice used (select_*), the window's phi and the NB2 alpha check.
    The model per type is chosen on backtest folds whose test week ends before the evaluation window
    starts (D8, #175), so the window's days never pick their own model.
    baseline forces a model per type (skips choose_baseline), e.g. while backtest skill is broken;
    config forecast.model_by_type does the same from config.yaml, and "auto" (the default) chooses.
    cfg is the full config: split.n_folds_* plus P5's ewma_delta, ewma_min_se and interval.
    """
    n_folds = {
        "slowdown": cfg["split"]["n_folds_slowdown"],
        "dark_small": cfg["split"]["n_folds_small"],
    }
    params = (_cfg(cfg, "ewma_delta"), _cfg(cfg, "ewma_min_se"), _cfg(cfg, "interval"))
    # fold 0 spans the radar history for both types (docs/shared.md: T - 89 .. T), in blocks as long
    # as a backtest fold's test week
    live = _live_splits(T, _cfg(cfg, "radar_history_days"), cfg["split"]["test_days"])
    expected, report = [], []
    observed = observed.assign(date=pd.to_datetime(observed["date"]))  # core may give plain dates
    for event_type, k in n_folds.items():
        f = observed[observed["event_type"] == event_type]
        f2, f10 = f[f["level"] == FINE], f[f["level"] == COARSE]
        dates = pd.DatetimeIndex(sorted(f2["date"].unique()))
        X2 = design_matrix(cells[cells["level"] == FINE], dates, event_type)
        f2 = f2.merge(X2, on=_ID, how="left")  # covariates joined once, not in every fold
        frames = (f2, f10, X2)
        fs = folds(T.date(), k)  # core fixes the 7-day embargo and 7-day test window

        fold_rows: dict[tuple[str, int], pd.DataFrame] = {}
        glm_fits: dict[int, tuple[pd.Series, float]] = {}
        skills = {
            name: backtest(
                f2, fs, _fold_model(name, frames, fs, params, fold_rows, glm_fits), params[1]
            )
            for name in ("ewma", "glm")
        }
        # choose on the folds whose test week ends before the evaluation window, never on days it scores
        sel = _selection_folds(fs, T)
        for i in sel:  # raises if a chosen-on test day is inside the evaluation window
            evaluation_split(T).assert_train(fs[i - 1].test(f2))
        picked = {n: t[t["fold"].isin(sel)] for n, t in skills.items()}
        if forced := (baseline or {}).get(event_type):
            chosen, why = forced, "forced by caller"
        elif fixed := _fixed_model(cfg, event_type):
            chosen, why = fixed, "config forecast.model_by_type"
        else:
            chosen, why = _choose_or_default(
                event_type, picked, decisions, when, _select_margin(cfg)
            )
        window = forecast_window(chosen, T, frames, *params)
        # fold 0 covers the radar history, not just the evaluation window (#269): older blocks
        # are each fitted on the days before them
        older = _live_rows(chosen, live[1:], frames, params)
        expected += [window, older, *(fold_rows[(chosen, i)] for i in range(1, k + 1))]

        prod = evaluation_split(T)
        alpha = nb2_alpha(prod, prod.train(f2), X2)
        # interval coverage of the chosen model's backtest rows with E > 0 (D7, #175)
        seen = f2.loc[f2["exposure"] > 0, [*_ID, "count"]]
        coverage = _fold_coverage(
            [fold_rows[(chosen, i)] for i in range(1, k + 1)], seen, params[2], event_type
        )
        for name, table in skills.items():
            report.append(
                {
                    "event_type": event_type,
                    "model": name,
                    "chosen": name == chosen,
                    "choice": why,  # how this type's model was picked: skill, forced, config or a fallback
                    "skill_mean": table["skill"].mean(),
                    "skill_min": table["skill"].min(),
                    "skill_max": table["skill"].max(),
                    # what the choice saw: folds before the evaluation window only
                    "select_folds": len(sel),
                    "select_mean": picked[name]["skill"].mean(),
                    "select_min": picked[name]["skill"].min(),
                    "select_max": picked[name]["skill"].max(),
                    "phi": window["phi"].iloc[0],
                    "nb2_alpha": alpha,
                    "coverage": coverage if name == chosen else np.nan,
                }
            )
    return pd.concat(expected, ignore_index=True), pd.DataFrame(report)


def _fold_coverage(
    rows_by_fold: list[pd.DataFrame], seen: pd.DataFrame, level: float, event_type: str
) -> float:
    """PIT coverage over the backtest folds' observed rows (D7, #175); each fold has its own phi.

    A row with mu NaN (unknown covariate) is not scored, never as zero; how many is logged.
    """
    hits, n, unknown = 0.0, 0, 0
    for rows in rows_by_fold:
        r = rows.merge(seen, on=_ID)
        unknown += int(r["mu"].isna().sum())
        r = r[r["mu"].notna()]
        if r.empty:  # no calm pass that week, as backtest skips
            continue
        hits += _pit_coverage(r["count"], r["mu"], r["phi"].iloc[0], level) * len(r)
        n += len(r)
    if unknown:
        log.warning(
            "forecast: %d observed %s fold rows have unknown mu; left out of coverage",
            unknown,
            event_type,
        )
    return hits / n if n else np.nan


def stage(
    T: pd.Timestamp,
    cfg: Mapping[str, Any],
    provenance: Literal["simulated", "real"],
    decisions: str | None,
    when: str,
    baseline: dict[str, str] | None = None,
) -> tuple[Path, pd.DataFrame]:
    """make all: read aggregate/observed and the cells layer; write forecast/expected.parquet.

    Returns the written path and the backtest report.
    """
    observed = read_stage("aggregate/observed")
    observed["date"] = pd.to_datetime(observed["date"])
    expected, report = forecast_all(observed, read_cells(), T, cfg, decisions, when, baseline)
    path = write_stage("forecast/expected", expected, provenance)
    _write_choice(path.with_name("baseline_choice.json"), T, report)
    return path, report


def _write_choice(path: Path, T: pd.Timestamp, report: pd.DataFrame) -> None:
    """The chosen model per type with the skill it was chosen on, beside forecast/expected (D8, #175).

    A P5 side file, not a stage file: nothing downstream reads it; it is there to check the choice.
    """
    rows = report.astype(object).where(report.notna(), None).to_dict(orient="records")
    path.write_text(json.dumps({"T": str(T.date()), "models": rows}, indent=2), encoding="utf-8")


def _selection_folds(fs: list[Split], T: pd.Timestamp) -> list[int]:
    """Numbers (1-based) of the backtest folds whose test week ends before the evaluation window starts.

    Those folds' fits and test days are all before the window, so choosing on them leaves the window out.
    """
    start = pd.Timestamp(evaluation_split(T).cutoff)
    keep = []
    for k, s in enumerate(fs, start=1):
        end = pd.Timestamp(s.cutoff) + pd.Timedelta(days=s.embargo_days + s.test_days)
        if end <= start:  # test days are [cutoff + embargo, end)
            keep.append(k)
    return keep


def _forecast_cfg(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    # TODO(P5): config.yaml is P1's file; until P1 adds the forecast block (#272), the spec's
    # rule applies: choose per type by the higher mean skill (model_by_type auto, margin 0).
    return cfg.get("forecast") or {}


def _fixed_model(cfg: Mapping[str, Any], event_type: str) -> str | None:
    """forecast.model_by_type: "auto" (choose) or {event_type: "ewma" | "glm" | "auto"}."""
    rule = _forecast_cfg(cfg).get("model_by_type", "auto")
    pick = rule if isinstance(rule, str) else rule.get(event_type, "auto")
    if pick not in ("auto", "ewma", "glm"):
        raise ValueError(f"forecast.model_by_type for {event_type}: unknown model {pick!r}")
    return None if pick == "auto" else pick


def _select_margin(cfg: Mapping[str, Any]) -> float:
    """forecast.select_margin: mean skill the GLM must gain over the EWMA to replace it."""
    # TODO(P5): 0 is the spec's plain "higher mean skill" until a margin is agreed
    return float(_forecast_cfg(cfg).get("select_margin", 0.0))


def _cfg(cfg: Mapping[str, Any], key: str) -> Any:
    if key not in cfg:
        raise KeyError(f"config.yaml has no {key!r}; P5's keys are listed in issue #69")
    return cfg[key]


def _choose_or_default(
    event_type: str,
    skills: dict[str, pd.DataFrame],
    decisions: str | None,
    when: str,
    margin: float = 0.0,
) -> tuple[str, str]:
    """choose_baseline, or EWMA (the spec's "build first" baseline) while skill is undefined (#58).

    Returns (model, why); why goes into the report. Nothing is written to DECISIONS.md in the fallback:
    no comparison was made.
    """
    try:
        return choose_baseline(event_type, skills, decisions, when, margin), "backtest skill"
    except ValueError as e:
        log.warning("forecast: %s; using ewma for %s (fallback)", e, event_type)
        return "ewma", f"fallback to ewma: {e}"


def run() -> None:
    """make all entry point: reads aggregate/observed and the cells layer, writes forecast/expected."""
    cfg, _ = load(CONFIG_PATH)
    when = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M")
    provenance = read_provenance("aggregate/observed")
    # a choice made on simulated data isn't a team decision, so only real runs are recorded
    decisions = str(ROOT / "DECISIONS.md") if provenance == "real" else None
    stage(pd.Timestamp(read_snapshot()["T"]), cfg, provenance, decisions, when)

"""Layer 5 on the residual (engine/evidence): unexplained excess and recurrence, with per-region nulls.

Toy results (spec "Toy evidence"): old-style rank scoring never found a planted recurring burst; phase-folding the
residual did, at a threshold set on worlds with nothing planted.
"""

from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, xlogy
from scipy.stats import nbinom, poisson

from core.grid import centroid


def residual_llr(y, mu_known, mu_prior) -> float:
    """Log-likelihood ratio of a region's looks under 'residual above prior' vs 'prior residual'.

    With M = sum(mu_known + mu_prior) and Y = sum(y): Y log(Y/M) - (Y - M) if Y > M, else 0 (the profiled
    Poisson excess). Ratios add over looks; a clean look lowers it. Known-answer test: test_evidence.py.
    """
    seen, want = float(np.sum(y)), float(np.sum(mu_known) + np.sum(mu_prior))
    if seen <= want:
        return 0.0
    if want == 0:
        raise ValueError(
            f"{seen:g} detections in looks that expected none: check mu_known and mu_prior"
        )
    return float(_excess(np.array(seen), np.array(want)))


def _excess(seen: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Elementwise Y log(Y/M) - (Y - M) where Y > M > 0, else 0."""
    out = np.zeros(np.shape(seen))
    up = (seen > want) & (want > 0)
    np.log(seen, out=out, where=up)
    return np.where(up, seen * (out - np.log(np.where(up, want, 1))) - (seen - want), 0.0)


def _count_excess(seen: np.ndarray, want: np.ndarray) -> np.ndarray:
    """_excess for whole counts, as redraws are: Y log Y comes from a table and M needs one log per row, not one per
    element. want broadcasts against seen. Same answers, several times faster (#570)."""
    n = np.arange(max(int(seen.max(initial=0)), 1) + 1)
    y_log_y = n * np.log(np.maximum(n, 1)) - n
    out = y_log_y[seen] - seen * np.log(np.where(want > 0, want, 1)) + want
    out[(seen <= want) | (want <= 0)] = 0.0
    return out


# Boats are whole, so a score often equals its threshold, but the two are added up in a different order: the last digit is
# lifted so that rounding never turns a tie into a flag (#595).
_TIE = 1 + 1e-9


def passed_by_chance(drawn: np.ndarray, rate: float) -> np.ndarray:
    """The score that chance alone passes at `rate`, from redraws along the last axis. The k-th largest of n redraws is
    passed k / (n + 1) of the time ("weibull"); numpy's default lets 0.35% through at 0.25% and 999 redraws (#582)."""
    return np.quantile(drawn, 1 - rate, axis=-1, method="weibull") * _TIE


def clumpiness(y, mu) -> float:
    """How far normal counts scatter beyond Poisson because boats come in groups: the c in variance = (1 + c) x mu
    that makes these independent counts most likely, 0 for Poisson. One number for the whole sea, so a region with
    a real burst cannot raise its own bar much (#559)."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    y, mu = y[mu > 0], mu[mu > 0]

    def loss(log_c: float) -> float:
        c = np.exp(log_c)
        return -float(
            (
                gammaln(y + mu / c) - gammaln(mu / c) + xlogy(y, c / (1 + c)) - mu / c * np.log1p(c)
            ).sum()
        )

    best = minimize_scalar(loss, bounds=(np.log(1e-6), np.log(1e3)), method="bounded")
    return float(np.exp(best.x))  # pyright: ignore[reportAttributeAccessIssue]


def same_day(y, mu, centres, reach_km: float) -> np.ndarray:
    """How busy each region (column) should have been on each day (row), judged by what the others showed that day, as
    a factor on mu (#673). Rough seas and the satellite's own good and bad days cover several regions at once.

    Neighbours count exp(-distance / reach_km); a region never counts for itself, so its own burst cannot hide itself.
    How far the factor follows them is learned from all days together. Each region's total stays what mu says."""
    y, mu, at = np.asarray(y, float), np.asarray(mu, float), np.asarray(centres, float)
    near = np.exp(-np.hypot(*(at[:, None] - at[None]).transpose(2, 0, 1)) / (reach_km * 1000))
    np.fill_diagonal(near, 0)
    seen, want = y @ near, mu @ near

    def factor(log_pull: float) -> np.ndarray:
        f = (np.exp(log_pull) + seen) / (np.exp(log_pull) + want)
        with np.errstate(invalid="ignore"):
            return np.nan_to_num(f * mu.sum(axis=0) / (f * mu).sum(axis=0), nan=1.0)

    def loss(log_pull: float) -> float:
        return -float(
            xlogy(y, factor(log_pull)).sum()
        )  # totals are fixed, so only the shape counts

    best = minimize_scalar(loss, bounds=(np.log(1e-2), np.log(1e4)), method="bounded")
    return factor(best.x)  # pyright: ignore[reportAttributeAccessIssue]


def same_day_looks(
    lk: pd.DataFrame, regions: pd.Series, reach_km: float
) -> tuple[np.ndarray, float]:
    """(own times its region's same_day factor, per look; clumpiness of the sea's days once that is known).
    lk: columns region, day, y and own (expected from the known layers and the region's own average)."""
    sea = lk.groupby(["day", "region"])[["y", "own"]].sum().unstack(fill_value=0.0)
    names = sea["own"].columns
    at = pd.DataFrame([centroid(str(c)) for c in regions.index], index=regions.index)
    factor = same_day(sea["y"], sea["own"], at.groupby(regions).mean().loc[names], reach_km)
    row = sea.index.get_indexer(pd.Index(lk["day"]))
    own = lk["own"].to_numpy() * factor[row, names.get_indexer(pd.Index(lk["region"]))]
    return own, clumpiness(sea["y"], sea["own"].to_numpy() * factor)


def _redraw(mu, clump: float, size, rng: np.random.Generator) -> np.ndarray:
    """Counts with mean mu and variance (1 + clump) x mu: chance alone, with boats as clumpy as normal traffic."""
    return rng.poisson(rng.gamma(np.asarray(mu) / clump, clump, size) if clump else mu, size)


def _share_excess(seen: np.ndarray, share: np.ndarray, total) -> np.ndarray:
    """Elementwise score of `seen` of the region's `total` detections falling where a `share` of them belongs, against
    all the rest (Kulldorff's conditional form): y log(y/m) + (Y - y) log((Y - y)/(Y - m)) with m = Y share, where
    y > m, else 0. The total is given, so a burst cannot raise the normal it is judged against (#568)."""
    rest = np.maximum(
        total - seen, 0
    )  # s1 counts boats in fractions: adding up may leave a hair below 0
    if np.issubdtype(
        np.asarray(seen).dtype, np.integer
    ):  # whole counts, as redraws are: several times faster
        n = np.arange(int(np.max(total, initial=0)) + 1)
        table = xlogy(n, n)
        parts = table[seen] + table[rest] - table[total]
    else:
        parts = xlogy(seen, seen) + xlogy(rest, rest) - xlogy(total, total)
    tiny = np.finfo(float).tiny  # where a share is 0 or 1 the count beside it is 0 too
    out = (
        parts - seen * np.log(np.maximum(share, tiny)) - rest * np.log(np.maximum(1 - share, tiny))
    )
    return np.where((seen > total * share) & (share > 0), out, 0.0)


def _deal_places(share, total: int, clump: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Where each of `total` detections falls in each of n redraws (rows): the index into share. As clumpy as normal
    traffic: what _redraw's counts are once their total is known (Dirichlet-multinomial).

    Dealt one by one (Pólya's urn): each detection either falls by share or joins an earlier one, so the work follows
    the detections, not the many empty places."""
    edge = np.cumsum(share)
    at = np.searchsorted(edge, rng.random((n, total)) * edge[-1], side="right")
    if clump:
        i = np.arange(total)
        joins = rng.random((n, total)) * (total / clump + i) < i
        # follow each detection to the first one of its group
        first = np.where(joins, (rng.random((n, total)) * i).astype(int), i)
        while (first != (up := np.take_along_axis(first, first, axis=1))).any():
            first = up
        at = np.take_along_axis(at, first, axis=1)
    return at


def _deal(share, total: int, clump: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """_deal_places as counts: one row per share, one column per redraw."""
    at = _deal_places(share, total, clump, n, rng)
    code = at + np.arange(n)[:, None] * len(share)
    return np.bincount(code.ravel(), minlength=n * len(share)).reshape(n, len(share)).T


@dataclass(frozen=True)
class Fold:
    llr: float
    period_days: float
    phase_days: float
    window_days: float
    cycles: int  # how many separate cycles have a detection inside the window


def fold(days, y, mu, periods, windows, drop_best: bool = False) -> Fold:
    """Best rhythm: for each period, phase (1-day steps) and window, how far the looks inside the window hold more than
    their share of the region's detections (_share_excess). days: day number of each look; mu: expected detections
    without the rhythm, of which only the shape over the days counts.

    drop_best: score each trial without its busiest cycle, so one busy day cannot pass as a rhythm (#601)."""
    d, seen, want = _daily(days, y, mu)
    grid, inside = _windows(d, periods, windows)
    if not want.sum() > 0:
        raise ValueError("expected nothing in any look: check mu")
    llr = _fold_llr(d, grid, inside, seen[:, None], want / want.sum(), drop_best)[:, 0]
    best = int(llr.argmax())
    period, phase, window = grid[best]
    hit = (inside[best] > 0) & (seen > 0)
    cycles = len(np.unique((d[hit] - phase) // period))
    return Fold(float(llr[best]), float(period), float(phase), float(window), cycles)


def _fold_llr(d, grid, inside, seen, share, drop_best: bool) -> np.ndarray:
    """Score of each trial (rows) for each column of seen (look days x worlds)."""
    total = seen.sum(axis=0)
    if not drop_best:
        got = (inside @ seen).astype(seen.dtype)
        return _share_excess(got, (inside @ share)[:, None], total)
    out = np.zeros((len(grid), seen.shape[1]))
    for i, (period, phase, _) in enumerate(grid):
        at = np.flatnonzero(inside[i])
        if not len(at):
            continue
        # look days are in order, so each cycle is one run of rows
        first = np.flatnonzero(np.diff((d[at] - phase) // period, prepend=-np.inf))
        got = np.add.reduceat(seen[at], first, axis=0)
        part = np.add.reduceat(share[at], first)
        # leave each cycle out in turn, as if it had not been watched, and keep the weakest: no single cycle can carry
        # a rhythm
        left = np.maximum(part.sum() - part, 0) / np.maximum(1 - part, np.finfo(float).tiny)
        rest = _share_excess(got.sum(axis=0) - got, left[:, None], total - got)
        out[i] = rest.min(axis=0)
    return out


def _daily(days, y, mu) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Look days in order, with that day's total detections and expectation."""
    d, at = np.unique(np.asarray(days, float), return_inverse=True)
    if not len(d):
        raise ValueError("no looks to fold")
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    if (bad := (y > 0) & (mu <= 0)).any():
        raise ValueError(f"{int(bad.sum())} looks have detections but expected none: check mu")
    return d, np.bincount(at, y), np.bincount(at, mu)


def _windows(d: np.ndarray, periods, windows) -> tuple[np.ndarray, np.ndarray]:
    """Every (period, phase, window) tried, and which look days fall inside each (one row per trial)."""
    grid = np.array([(p, f, w) for p in periods for f in np.arange(0, p, 1.0) for w in windows])
    period, phase, window = grid.T[:, :, None]
    return grid, ((d - phase) % period < window).astype(float)


def fold_draws(
    days, y, mu, periods, windows, n: int, rng: np.random.Generator, drop_best=False, clump=0.0
) -> np.ndarray:
    """fold().llr of n redraws: the region's own number of detections dealt out again over its look days (_deal).
    Detections counted in fractions (s1) are rounded up, so the last part of a boat never lowers the bar.

    Not a circular shift of (y, mu): sliding a series in time keeps its rhythm, and fold searches every phase, so a
    real burst scores as high in its own null (#490). This null is only as good as mu and clump: a normal set
    too low raises false alarms.
    """
    d, seen, want = _daily(days, y, mu)
    total, share = ceil(seen.sum()), want / want.sum()
    if not total:
        return np.zeros(n)
    grid, inside = _windows(d, periods, windows)
    drawn = _deal(share, total, clump, n, rng)
    return _fold_llr(d, grid, inside, drawn, share, drop_best).max(axis=0)


def null_threshold(
    days, y, mu, periods, windows, rate: float, n: int, rng, drop_best=False, clump=0.0
) -> float:
    """The fold llr this region exceeds by chance at `rate`."""
    drawn = fold_draws(days, y, mu, periods, windows, n, rng, drop_best, clump)
    return float(passed_by_chance(drawn, rate))


@dataclass(frozen=True)
class Burst:
    llr: float
    start_day: float
    length_days: float


def burst(days, y, mu) -> Burst:
    """The one-off stretch of days that holds the most detections for its share of what the region was expected to hold
    (Kulldorff's scan, over time). Windows start on a look day and last 1, 2, 4, ... days, up to half the time watched,
    so a busy day and a busy season are both found. mu: only its shape over the days counts."""
    d, seen, want = _daily(days, y, mu)
    spans, total = _spans(d), seen.sum()
    if not want.sum() > 0:
        raise ValueError("expected nothing in any look: check mu")
    share = want / want.sum()
    llr = np.array([_share_excess(_within(seen, e), _within(share, e), total) for _, e in spans])
    k, i = np.unravel_index(llr.argmax(), llr.shape)
    return Burst(float(llr[k, i]), float(d[i]), float(spans[k][0]))


def burst_draws(days, y, mu, n: int, rng: np.random.Generator, clump: float = 0.0) -> np.ndarray:
    """burst().llr of n redraws: the region's own number of detections, dealt out again over its look days in
    proportion to mu (_deal)."""
    d, seen, want = _daily(days, y, mu)
    total, share = ceil(seen.sum()), want / want.sum()
    best = np.zeros(n)
    if not total:
        return best
    drawn = _deal(share, total, clump, n, rng)
    for _, end in _spans(d):
        got = _share_excess(_within(drawn, end), _within(share, end)[:, None], total)
        best = np.maximum(best, got.max(axis=0))
    return best


def burst_threshold(days, y, mu, rate: float, n: int, rng, clump: float = 0.0) -> float:
    """The burst llr this region exceeds by chance at `rate`."""
    return float(passed_by_chance(burst_draws(days, y, mu, n, rng, clump), rate))


def _spans(d: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """(length, end) per window length: a window starting on look day i covers look days i to end[i] - 1."""
    out, length = [], 1
    while length == 1 or length <= (d[-1] - d[0] + 1) / 2:
        out.append((length, np.searchsorted(d, d + length)))
        length *= 2
    return out


def _within(values: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Sum of values from each look day to its window's end."""
    total = np.concatenate([np.zeros((1, *values.shape[1:]), values.dtype), values.cumsum(axis=0)])
    return total[end] - total[:-1]


@dataclass(frozen=True)
class Cluster:
    llr: float
    cells: np.ndarray  # positions in the arrays given to scan


def scan(x_m, y_m, y, mu) -> Cluster:
    """The group of neighbouring cells in one region with the strongest excess (Kulldorff's circular scan): each cell
    with its nearest neighbours, every size up to the whole region. y, mu: detections and expectation per cell."""
    order = _nearest(x_m, y_m)
    y, mu = _per_cell(y, mu)
    llr = _excess(y[order].cumsum(axis=1), mu[order].cumsum(axis=1))
    centre, size = np.unravel_index(llr.argmax(), llr.shape)
    return Cluster(float(llr[centre, size]), order[centre, : size + 1])


def scan_draws(x_m, y_m, mu, n: int, rng: np.random.Generator) -> np.ndarray:
    """scan().llr of n redraws of the region's detections from Poisson(mu). Only as good as mu, as fold_draws."""
    order = _nearest(x_m, y_m)
    _, mu = _per_cell(np.zeros(len(order)), mu)
    drawn = rng.poisson(mu[:, None], (len(mu), n))
    best = np.zeros(n)
    for near in order:  # one centre at a time keeps memory small in a large region
        got = _count_excess(drawn[near].cumsum(axis=0), mu[near].cumsum()[:, None])
        best = np.maximum(best, got.max(axis=0))
    return best


def scan_threshold(x_m, y_m, mu, rate: float, n: int, rng: np.random.Generator) -> float:
    """The scan llr this region exceeds by chance at `rate`."""
    return float(passed_by_chance(scan_draws(x_m, y_m, mu, n, rng), rate))


def _nearest(x_m, y_m) -> np.ndarray:
    """For each cell, every cell of the region from nearest to farthest, itself first."""
    x, y = np.asarray(x_m, float), np.asarray(y_m, float)
    if not len(x):
        raise ValueError("no cells to scan")
    return np.argsort(np.hypot(x[:, None] - x, y[:, None] - y), axis=1, kind="stable")


def _per_cell(y, mu) -> tuple[np.ndarray, np.ndarray]:
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    if (bad := (y > 0) & (mu <= 0)).any():
        raise ValueError(f"{int(bad.sum())} cells have detections but expected none: check mu")
    return y, mu


@dataclass(frozen=True)
class Spell:
    llr: float
    cells: np.ndarray  # positions in the xy given to Visits
    start_day: float
    length_days: float


# sizes of spot tried: a cell with its nearest, up to about 7 km across
_SPOT_CELLS = (1, 2, 4, 7, 12)
_SPELL_DAYS = 2 ** np.arange(8)  # 1 to 128 days; a longer stay is a cluster


class Visits:
    """A few boats at one small spot within a few days or weeks: Kulldorff's scan over place and time together (#592).
    Cluster needs a spot to stay busy and burst needs a whole region to be, so neither sees six boats in one cove.

    A spell scores as the weaker of two answers: more than the spot's share of its region's detections, and more than
    the stretch's share of the spot's own. Without the second, a spot that is always busy would be a spell as well as
    a cluster. Totals are held fixed, as for burst. Windows start on a day with a detection, where the best one always
    does, and need more than one boat."""

    def __init__(self, xy: np.ndarray, cell, days):
        """One region's looks. xy: cell centres in metres; cell: row in xy of each look, days: its day number."""
        near = np.argsort(np.hypot(*(xy[:, None] - xy).transpose(2, 0, 1)), axis=1, kind="stable")
        spots = {tuple(sorted(row[:k])) for k in _SPOT_CELLS if k <= len(xy) for row in near}
        self.spots = np.zeros((len(spots), len(xy)))
        for i, members in enumerate(sorted(spots)):
            self.spots[i, list(members)] = 1
        # the spots each cell belongs to, one cell after another
        cells, self.member = np.nonzero(self.spots.T)
        self.first = np.searchsorted(cells, np.arange(len(xy) + 1))
        self.days, day = np.unique(np.asarray(days, float), return_inverse=True)
        code = np.asarray(cell) * len(self.days) + day
        self.looked, self.row = np.unique(code, return_inverse=True)  # looked (cell, day)

    def _share(self, mu) -> tuple[np.ndarray, np.ndarray]:
        """(share of the region's detections each looked cell and day should have; the same per spot, added up over
        the days before each)."""
        want = np.bincount(self.row, np.asarray(mu, float))
        if not want.sum() > 0:
            raise ValueError("expected nothing in any look: check mu")
        share = want / want.sum()
        full = np.zeros(self.spots.shape[1] * len(self.days))
        full[self.looked] = share
        by_day = self.spots @ full.reshape(-1, len(self.days))
        return share, np.concatenate([np.zeros((len(by_day), 1)), by_day.cumsum(axis=1)], axis=1)

    def best(self, y, mu) -> Spell:
        """The strongest spell. y, mu: detections and expectation per look; only mu's shape counts."""
        seen = np.bincount(self.row, np.asarray(y, float))
        share, before = self._share(mu)
        if ((seen > 0) & (share <= 0)).any():
            raise ValueError("detections in looks that expected none: check mu")
        hit = np.flatnonzero(seen)
        if len(hit):
            llr, spot, start = self._scores(
                before, np.zeros(len(hit), int), hit, seen[hit], seen.sum()
            )
            k, i = np.unravel_index(llr.argmax(), llr.shape)
            if llr[k, i] > 0:
                cells = np.flatnonzero(self.spots[spot[i]])
                return Spell(
                    float(llr[k, i]), cells, float(self.days[start[i]]), float(_SPELL_DAYS[k])
                )
        return Spell(0.0, np.array([], int), float(self.days[0]), 1.0)

    def _scores(
        self, before, sea, row, boats, total: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(score per window length and start; spot and first day of each start). One start per detection and spot that
        holds it, sorted by redraw, so spots without boats cost nothing. sea: which redraw each detection is in, row:
        its place in self.looked, boats: how many."""
        cell, day = np.divmod(self.looked[row], len(self.days))
        n = self.first[cell + 1] - self.first[cell]  # spots per detection
        one = np.repeat(np.arange(len(row)), n)
        spot = self.member[np.arange(n.sum()) + np.repeat(self.first[cell] - n.cumsum() + n, n)]
        place = sea[one] * len(self.spots) + spot
        # so far apart that no window reaches the next place
        span = self.days[-1] - self.days[0] + 2 * _SPELL_DAYS[-1]
        when = place * span + self.days[day[one]] - self.days[0]
        order = np.argsort(when, kind="stable")
        when, place, spot, one = when[order], place[order], spot[order], one[order]
        so_far = np.concatenate([[0], boats[one].cumsum()])
        start = day[one]
        ours = (
            so_far[np.searchsorted(place, place, "right")] - so_far[np.searchsorted(place, place)]
        )
        here = so_far[np.searchsorted(when, when)]
        llr = np.zeros((len(_SPELL_DAYS), len(when)))
        for k, length in enumerate(_SPELL_DAYS):
            got = so_far[np.searchsorted(when, when + length)] - here
            more = np.flatnonzero(got > 1)  # one boat is no spell, and most windows hold just one
            end = np.searchsorted(self.days, self.days + length)[start[more]]
            share = before[spot[more], end] - before[spot[more], start[more]]
            own = np.minimum(share / before[spot[more], -1], 1)
            region = _share_excess(got[more], share, total)
            llr[k, more] = np.minimum(region, _share_excess(got[more], own, ours[more]))
        return llr, spot, start

    def draws(self, y, mu, n: int, rng: np.random.Generator, clump: float = 0.0) -> np.ndarray:
        """best().llr of n redraws: the region's own number of detections dealt out again over the cells and days it
        was looked at (_deal_places)."""
        total = ceil(float(np.sum(y)))
        if not total:
            return np.zeros(n)
        share, before = self._share(mu)
        best = np.zeros(n)
        # in parts, to keep memory small
        for some in np.array_split(np.arange(n), ceil(n * total / 20_000)):
            row = _deal_places(share, total, clump, len(some), rng).ravel()
            sea = np.repeat(np.arange(len(some)), total)
            llr, *_ = self._scores(before, sea, row, np.ones(len(row), int), total)
            # starts come sorted by redraw, and each redraw has at least one
            cell = self.looked[row] // len(self.days)
            starts = np.bincount(sea, self.first[cell + 1] - self.first[cell]).astype(int)
            best[some] = np.maximum.reduceat(llr.max(axis=0), starts.cumsum() - starts)
        return best

    def threshold(self, y, mu, rate: float, n: int, rng, clump: float = 0.0) -> float:
        """The spell llr this region exceeds by chance at `rate`."""
        return float(passed_by_chance(self.draws(y, mu, n, rng, clump), rate))


def excess_threshold(mu_total: float, rate: float, clump: float = 0.0) -> float:
    """The residual_llr a region exceeds by chance at most at `rate`. Exact (#651): its total is Poisson(mu_total), or
    as clumpy as _redraw makes it. The third largest of 999 redraws moved the bar by a fifth from run to run."""
    if clump > 0 and mu_total > 0:
        most = nbinom.isf(rate, mu_total / clump, 1 / (1 + clump))
    else:
        most = poisson.isf(rate, mu_total)
    return float(_excess(np.array(most), np.array(mu_total))) * _TIE


def excess_chance(y: float, mu_total: float, clump: float = 0.0) -> float:
    """Chance of a total of y or more in a region where excess_threshold's normal holds."""
    if clump > 0 and mu_total > 0:
        return float(nbinom.sf(ceil(y) - 1, mu_total / clump, 1 / (1 + clump)))
    return float(poisson.sf(ceil(y) - 1, mu_total))


def against_chance(llr: float, draws, rate: float, n: int, finer: int) -> tuple[float, float]:
    """(the bar chance passes at `rate`, how often chance scores llr or more), from n redraws; draws(n) gives their scores.

    Few redraws reach the bar, so it moves by about a tenth from one set to the next. Where llr is anywhere near it, or
    over it, both come from a fresh set `finer` times as large (#610)."""

    def judge(best):
        return float(passed_by_chance(best, rate)), (1 + int((best >= llr).sum())) / (len(best) + 1)

    bar, chance = judge(draws(n))
    if finer > 1 and chance < _NEAR * rate:
        bar, chance = judge(np.concatenate([draws(n) for _ in range(finer)]))
    return bar, chance


_NEAR = 5  # times the wanted rate: closer to the bar than this gets the larger set
KINDS = ("excess", "cluster", "burst", "spell", "recurrence")
_COLUMNS = [
    "view",
    "region_id",
    "kind",
    "llr",
    "threshold",
    "chance",
    "start_date",
    "period_days",
    "phase_days",
    "window_days",
    "cycles",
    "cells",
]


def chance_rate(looks: pd.DataFrame, per_region_year: float) -> float:
    """Share of tests of one kind that chance alone may flag: per_region_year false alarms per region, shared equally
    by the kinds, over the years the looks span."""
    days = pd.to_datetime(looks["date"])
    return per_region_year * ((days.max() - days.min()).days + 1) / 365.25 / len(KINDS)


def table(
    looks: pd.DataFrame,
    regions: pd.Series,
    expected: pd.DataFrame,
    periods,
    windows,
    per_region_year: float,
    n_shuffles: int,
    rng: np.random.Generator,
    same_day_reach_km: float,
    view: str = "all",
    finer: int = 1,
    season: float | np.ndarray = 1.0,
) -> pd.DataFrame:
    """engine/evidence rows of one view (looks.views): five questions per region, each against its own redrawn null.

    excess: does the whole region hold more than the known layer plus the sea's average residual (one rate, the same
        everywhere)?
    cluster: does a group of its cells hold more than the region's own average?
    burst: did it hold more than its own average for one stretch of days?
    spell: did a small spot in it hold more than its share, and more than its own usual, for one stretch of days?
    recurrence: does its activity come back at a regular phase, beyond its own average, even without its best cycle?

    Detections at listed fixed objects (y_fixed, #581) stay out of excess and cluster. Each object's rate is fitted to
    its own count, so over all looks it has no excess, and leaving it in would only drown boats beside it. Burst and
    recurrence keep them: a busy week at a buoy still counts. So does spell. Those three also expect more on days when the neighbours
    ran high (same_day, reach same_day_reach_km). looks must be the ones the model was fitted on.
    season: layers.season of each look; expected holds it already, and the
    sea's average follows it too, so a busy summer everywhere is no region's excess or burst (#591).

    per_region_year false alarms are shared equally by the five over the years the looks span.
    """
    days = pd.to_datetime(looks["date"])
    rate = chance_rate(looks, per_region_year)
    if rate * n_shuffles < 1:
        raise ValueError(f"{n_shuffles} redraws cannot resolve a false-alarm rate of {rate:.2g}")
    seen = looks["exposure"] * looks["p_detect"] * season
    everywhere = max(0.0, (looks["y"] - expected["mu_known"]).sum() / seen.sum())
    lk = looks.assign(
        region=looks["cell_id"].map(regions),
        day=(days - days.min()).dt.days,
        known=expected["mu_known"],
        sea=everywhere * seen,
        still=looks.get("y_fixed", 0.0),
        own=expected["mu_known"] + expected["mu_residual"],
    )
    lk["on_day"], clump = same_day_looks(lk, regions, same_day_reach_km)
    rows = []

    def null(llr, draws, *args, **kw):
        bar, chance = against_chance(
            llr, lambda n: draws(*args, n, rng, **kw), rate, n_shuffles, finer
        )
        return {"llr": llr, "threshold": bar, "chance": chance}

    for name, g in lk.groupby("region"):
        cell = g.groupby("cell_id")[["y", "own", "still"]].sum()
        cell = cell[["y", "own"]].sub(cell["still"], axis=0)
        x, y_m = np.array([centroid(str(c)) for c in cell.index]).T
        best = scan(x, y_m, cell["y"], cell["own"])
        own = (g["day"], g["y"], g["on_day"])
        once = burst(*own)
        turn = fold(*own, periods, windows, drop_best=True)
        visits = Visits(
            np.column_stack([x, y_m]), cell.index.get_indexer(pd.Index(g["cell_id"])), g["day"]
        )
        stay = visits.best(g["y"], g["on_day"])
        still = g["still"].sum()
        known = g["known"].sum() - still
        total = float(known + g["sea"].sum())
        rows += [
            {"kind": "excess", "llr": residual_llr(g["y"].sum() - still, known, g["sea"]),
             "threshold": excess_threshold(total, rate, clump),
             "chance": excess_chance(g["y"].sum() - still, total, clump)},
            {"kind": "cluster", "cells": " ".join(cell.index[best.cells]),
             **null(best.llr, scan_draws, x, y_m, cell["own"])},
            {"kind": "burst", "window_days": once.length_days,
             "start_date": (days.min() + pd.Timedelta(days=once.start_day)).date(),
             **null(once.llr, burst_draws, *own, clump=clump)},
            {"kind": "spell", "window_days": stay.length_days,
             "start_date": (days.min() + pd.Timedelta(days=stay.start_day)).date(),
             "cells": " ".join(cell.index[stay.cells]),
             **null(stay.llr, visits.draws, g["y"], g["on_day"], clump=clump)},
            {"kind": "recurrence", "period_days": turn.period_days,
             "phase_days": turn.phase_days, "window_days": turn.window_days, "cycles": turn.cycles,
             **null(turn.llr, fold_draws, *own, periods, windows, drop_best=True, clump=clump)},
        ]  # fmt: skip
        for row in rows[-len(KINDS) :]:
            row["region_id"] = name
    out = pd.DataFrame(rows).assign(view=view).reindex(columns=_COLUMNS)
    return out.assign(flag=out["llr"] > out["threshold"])

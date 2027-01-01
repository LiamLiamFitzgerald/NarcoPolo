"""Simulator tests for the lag link: follow-up exposure and link score through the link table (issue 56)."""

import math
import shutil
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

import detectors
from core import io
from core.config import load
from core.grid import FINE, centroid, neighbours
from fuse import link_table, sites
from fuse._common import PARAMS
from fuse.link import _exposure, _link_slowdowns, _lookup, _u_small
from sim.tests.season import simulate


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p6link")
    mp = pytest.MonkeyPatch()
    mp.setenv("NARCO_DATA", str(tmp / "data"))
    cfg = tmp / "config.yaml"
    shutil.copy(io.ROOT / "config.yaml", cfg)
    mp.setattr(io, "CONFIG_PATH", cfg)
    simulate(load(cfg)[0], 20261127)
    detectors.run_cells()  # the real fuse/cells; the simulator writes none (#428)
    names = ["fuse/cells", "aggregate/observed", "match/events"]
    yield {n: io.read_stage(n) for n in names} | {"T": io.read_snapshot()["T"]}
    mp.undo()


@pytest.fixture(scope="module")
def grid(sim):
    """Simulator cell ids, a slowdown cell, one neighbour within 4 km and one cell beyond it."""
    obs = sim["aggregate/observed"]
    ids = sorted(obs.loc[obs["level"] == FINE, "cell_id"].unique())
    nbrs = neighbours(ids, PARAMS["link_radius_m"])
    c = next(c for c in ids if len(nbrs[c]) >= 8)
    near = nbrs[c][0]
    cx, cy = centroid(c)
    far = next(o for o in ids if 4000 < math.hypot(centroid(o)[0] - cx, centroid(o)[1] - cy) < 8000)
    return ids, nbrs, c, near, far


D0 = pd.Timestamp("2026-10-01")


def _frames(rows):
    """Tiny dark_small observed and fuse/cells frames from (cell, day offset, count, exposure, U) rows."""
    obs = pd.DataFrame(
        [
            {
                "cell_id": c,
                "level": FINE,
                "date": D0 + timedelta(days=k),
                "event_type": "dark_small",
            }
            | {"count": n, "exposure": e}
            for c, k, n, e, _ in rows
        ]
    )
    cells = obs[obs["exposure"] > 0].assign(U=[u for *_, e, u in rows if e > 0])
    return obs, cells


def _one(U, E, nbrs, c, k=0):
    """(best decayed U_small, X) for one slowdown in cell c on day k, via the link table; L = U_slowdown x best."""
    best, X = _lookup(link_table(U, E, nbrs), [c], pd.DatetimeIndex([D0 + timedelta(days=k)]))
    return best[0], X[0]


def test_planted_visit_two_days_later_within_4km_gets_the_hand_computed_L(grid):
    _, nbrs, c, near, far = grid
    obs, cells = _frames(
        [
            (near, 2, 1.0, 1.0, 0.9),  # the planted visit
            (c, 5, 1.0, 1.0, 0.95),  # later and so more decayed: 0.95 e^(-5/3) < 0.9 e^(-2/3)
            (far, 1, 1.0, 1.0, 1.0),  # beyond 4 km: not in N
            (near, 9, 1.0, 1.0, 1.0),  # after the 7-day window
        ]
    )
    U, E = _u_small(cells, obs), _exposure(obs)
    best, X = _one(U, E, nbrs, c)
    assert 0.8 * best == pytest.approx(0.8 * 0.9 * math.exp(-2 / 3))
    assert X == 2.0  # near day 2 + c day 5; far and day 9 left out


def test_zero_followup_exposure_gives_none_never_zero(grid):
    _, nbrs, c, near, _ = grid
    obs, cells = _frames(
        [(near, 3, 0.0, 0.0, 0.0), (near, 10, 1.0, 1.0, 0.9)]
    )  # only seen after the window
    U, E = _u_small(cells, obs), _exposure(obs)
    assert _one(U, E, nbrs, c) == (-np.inf, 0.0)  # no observed row in the window: no score
    links = _link_slowdowns(
        pd.concat([cells, _slow_cells([c])]), obs, _events([c]), D0 + timedelta(days=20)
    )
    assert links["X"].iloc[0] == 0.0 and np.isnan(
        links["L"].iloc[0]
    )  # follow-up unobserved, L missing


def test_followup_of_only_quiet_observed_days_gets_L_zero(grid):
    _, nbrs, c, near, _ = grid
    # observed, nothing seen; the tied-rank U of 0.45 must not count (A5)
    obs, cells = _frames([(near, 1, 0.0, 1.0, 0.45), (c, 4, 0.0, 0.6, 0.45)])
    U, E = _u_small(cells, obs), _exposure(obs)
    best, X = _one(U, E, nbrs, c)
    assert X == pytest.approx(1.6) and best == 0.0  # we looked and nothing came


def test_same_day_pickup_is_linked_without_decay(grid):
    _, nbrs, c, near, _ = grid
    obs, cells = _frames(
        [(near, 0, 1.0, 1.0, 0.7), (near, -1, 1.0, 1.0, 1.0)]
    )  # the day before is not a follow-up
    U, E = _u_small(cells, obs), _exposure(obs)
    best, X = _one(U, E, nbrs, c)
    assert 0.8 * best == pytest.approx(0.8 * 0.7) and X == 1.0


def _events(cells, k=0):
    return pd.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(len(cells))],
            "event_type": "slowdown",
            "time_utc": pd.Timestamp(D0 + timedelta(days=k), tz="UTC") + timedelta(hours=12),
            "cell_id": cells,
        }
    )


def _slow_cells(cells, k=0, U=0.8):
    return pd.DataFrame(
        {"cell_id": cells, "date": D0 + timedelta(days=k), "event_type": "slowdown", "U": U}
    )


@pytest.mark.slow
def test_every_simulator_slowdown_is_linked_unobserved_or_out_of_range(sim):
    cells, obs, ev, T = sim["fuse/cells"], sim["aggregate/observed"], sim["match/events"], sim["T"]
    links = _link_slowdowns(cells, obs, ev, T)
    slow = ev[ev["event_type"] == "slowdown"]
    assert len(links) == len(slow) > 0
    assert links["L"].notna().any() and (links["X"] == 0).any()  # both kinds occur on the simulator
    assert (
        links["X"].isna().any()
    )  # the simulator's 120 days are longer than the 90-day radar history
    assert links.loc[links["X"] == 0, "L"].isna().all()  # follow-up unobserved: never L = 0
    assert links.loc[links["X"].isna(), "L"].isna().all()
    assert links["L"].dropna().between(0, 1).all()
    assert (links["age_days"] >= 0).all()


def test_exposure_with_no_scored_followup_counts_as_followup_unobserved(grid):
    """#439: the follow-up cell-day was observed (X > 0) but is unscored (U NaN): no L, and sites() counts the
    slowdown as follow-up unobserved instead of dropping it from every count."""
    _, _, c, near, _ = grid
    obs, cells = _frames([(near, 1, 1.0, 1.0, np.nan)])
    assert _u_small(cells, obs).empty  # an unscored row never enters the link as a score
    links = _link_slowdowns(
        pd.concat([cells, _slow_cells([c])]), obs, _events([c]), D0 + timedelta(days=20)
    )
    assert links["X"].iloc[0] == 1.0 and np.isnan(links["L"].iloc[0])
    site = sites(links).iloc[0]
    assert site["n_slowdowns"] == 1 and site["followup_unobserved"] == 1 and site["S"] == 0.0


def test_slowdown_whose_window_misses_the_radar_history_gets_no_X_and_no_L(grid):
    _, _, c, near, _ = grid
    obs, cells = _frames([(near, 0, 1.0, 1.0, 0.9)])
    ev, sc = (
        _events([c], k=-8),
        _slow_cells([c], k=-8),
    )  # window [day -8, day -1] ends before radar starts
    links = _link_slowdowns(pd.concat([cells, sc]), obs, ev, D0 + timedelta(days=5))
    assert np.isnan(links["X"].iloc[0]) and np.isnan(links["L"].iloc[0])
    ev, sc = (
        _events([c], k=-7),
        _slow_cells([c], k=-7),
    )  # window reaches day 0: linked, 7 days of decay
    L = _link_slowdowns(pd.concat([cells, sc]), obs, ev, D0 + timedelta(days=5))["L"].iloc[0]
    assert L == pytest.approx(0.8 * 0.9 * math.exp(-7 / 3))


def test_unobserved_rows_before_the_radar_history_do_not_count_as_followup_unobserved(grid):
    _, _, c, near, _ = grid
    # E = 0 dark_small rows 100 days back (outside T - 89 .. T): the slowdown there is out of range, not X = 0
    obs, cells = _frames([(near, -100, 0.0, 0.0, 0.0), (near, 0, 1.0, 1.0, 0.9)])
    ev, sc = _events([c], k=-100), _slow_cells([c], k=-100)
    links = _link_slowdowns(pd.concat([cells, sc]), obs, ev, D0 + timedelta(days=5))
    assert np.isnan(links["X"].iloc[0])


def test_link_rows_carry_no_ship_identity(sim):
    links = _link_slowdowns(
        sim["fuse/cells"], sim["aggregate/observed"], sim["match/events"], sim["T"]
    )
    assert "ship_key" not in links.columns
    assert list(links.columns) == [
        "event_id",
        "cell_id",
        "date",
        "U",
        "X",
        "L",
        "age_days",
        "pending",
    ]


def test_slowdown_inside_its_followup_window_is_pending_not_linked_not_unobserved(grid):
    """#439: 2 days before T the 7-day window is open: followup_pending, no L (never a zero-filled score), out of S."""
    _, _, c, near, _ = grid
    obs, cells = _frames(
        [(near, 1, 1.0, 1.0, 0.9)]
    )  # partly observed follow-up: X > 0, a real pick-up
    links = _link_slowdowns(
        pd.concat([cells, _slow_cells([c])]), obs, _events([c]), D0 + timedelta(days=2)
    )
    assert links["pending"].iloc[0] and links["X"].iloc[0] > 0 and np.isnan(links["L"].iloc[0])
    site = sites(links).iloc[0]
    assert site["n_slowdowns"] == 1 and site["followup_pending"] == 1
    assert site["followup_unobserved"] == 0 and site["S"] == 0.0 and site["recurrence"] == 0
    # exactly link_days before T the window has just closed
    closed = _link_slowdowns(
        pd.concat([cells, _slow_cells([c])]), obs, _events([c]), D0 + timedelta(days=7)
    )
    assert not closed["pending"].iloc[0] and closed["L"].iloc[0] > 0


def test_slowdown_ten_days_before_T_is_evaluated_normally(grid):
    _, _, c, near, _ = grid
    obs, cells = _frames([(near, 1, 1.0, 1.0, 0.9)])
    links = _link_slowdowns(
        pd.concat([cells, _slow_cells([c])]), obs, _events([c]), D0 + timedelta(days=10)
    )
    assert not links["pending"].iloc[0]
    assert links["L"].iloc[0] == pytest.approx(0.8 * 0.9 * math.exp(-1 / 3))
    site = sites(links).iloc[0]
    assert site["followup_pending"] == 0 and site["followup_unobserved"] == 0 and site["S"] > 0


def test_pending_slowdowns_are_left_out_of_the_permutation(grid):
    from fuse.link import permutation

    _, nbrs, c, near, _ = grid
    obs, cells = _frames([(near, 1, 1.0, 1.0, 0.9)])
    cells = pd.concat([cells, _slow_cells([c])])
    table = link_table(_u_small(cells, obs), _exposure(obs), nbrs)
    slow = _link_slowdowns(cells, obs, _events([c]), D0 + timedelta(days=10))
    assert permutation(slow, table, n=20, shift_days=3, seed=1)[c] < 1.0  # tested
    slow["pending"] = True
    assert permutation(slow, table, n=20, shift_days=3, seed=1)[c] == 1.0  # not tested

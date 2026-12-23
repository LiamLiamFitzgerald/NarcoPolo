"""#321 "explain away": small-boat activity inside a known normal cluster, in a week of normal fishing, is not
drop-off evidence. Known answers on hand-built frames, then the simulator (#360 fishing boats, P4's dark_small split)."""

import shutil

import pandas as pd
import pytest

from core import io
from core.config import load
from fuse import link
from fuse._common import PARAMS
from sim.tests.season import simulate

MON = pd.Timestamp("2026-11-02")  # a Monday


def _frames(rows):
    """observed + expected from (cell, day offset, type, count, mu) rows; exposure 1 everywhere."""
    obs = pd.DataFrame(
        [{"cell_id": c, "level": 2000, "date": MON + pd.Timedelta(days=d), "event_type": t, "count": n,
          "exposure": 1.0} for c, d, t, n, _ in rows]
    )  # fmt: skip
    exp = pd.DataFrame(
        [{"cell_id": c, "date": MON + pd.Timedelta(days=d), "event_type": t, "mu": mu,
          "phi": 1.0, "lo90": 0.0, "hi90": 3 * mu + 1, "fold": 0} for c, d, t, _, mu in rows]
    ).astype({"fold": "Int64"})  # fmt: skip
    return obs, exp


def test_explained_needs_a_normal_cluster_and_a_normal_week():
    rows = [
        ("ground", 0, "dark_small", 1, 0.5), ("ground", 0, "dark_medium", 1, 1.0),  # fishing ground, normal week
        ("busy", 0, "dark_small", 1, 0.5), ("busy", 0, "dark_medium", 30, 1.0),  # fishing ground, flagged week
        ("open", 0, "dark_small", 1, 0.5), ("open", 0, "dark_medium", 0, 0.01),  # offshore, quiet: never explained
        ("nomap", 0, "dark_small", 1, 0.5), ("nomap", 0, "dark_medium", 0, 0.01),  # no inshore map, quiet
    ]  # fmt: skip
    obs, exp = _frames(rows)
    layers = pd.DataFrame(
        {"cell_id": ["ground", "busy", "open", "nomap"], "inshore_frac": [0.5, 0.5, 0.0, None]}
    )
    got = link._explained(obs, exp, layers)
    assert got is not None
    assert {c for c, _ in got} == {"ground"}
    assert (
        link._explained(obs[obs["event_type"] != "dark_medium"], exp, layers) is None
    )  # unknown: nothing


def test_top_frac_normal_rate_makes_a_cluster_without_a_map():
    """A cell with no inshore map but the highest normal fishing-size rate (top top_frac) is a normal cluster."""
    cells = [f"c{i}" for i in range(20)]
    rows = [(c, 0, "dark_medium", 0, 0.01) for c in cells[1:]] + [
        (c, 0, "dark_small", 1, 0.5) for c in cells
    ]
    rows += [("c0", 0, "dark_medium", 3, 3.0)]
    obs, exp = _frames(rows)
    layers = pd.DataFrame({"cell_id": cells, "inshore_frac": [None] * 20})
    got = link._explained(obs, exp, layers)
    assert got is not None and {c for c, _ in got} == {"c0"}
    assert PARAMS["top_frac"] * 20 >= 1  # c0 alone is the top 10%


def test_u_small_is_zero_on_explained_cell_days():
    obs, _ = _frames([("a", 0, "dark_small", 2, 0.5), ("b", 0, "dark_small", 2, 0.5)])
    cells = obs.assign(U=0.9)[["cell_id", "date", "event_type", "U"]]
    explained = pd.MultiIndex.from_tuples([("a", MON)], names=["cell_id", "date"])
    u = link._u_small(cells, obs, explained)
    assert u.loc[("a", MON)] == 0.0 and u.loc[("b", MON)] == 0.9


@pytest.mark.parametrize("seed", [1, 3])
def test_fishing_grounds_leave_the_drop_off_shortlist_and_the_drop_site_stays(
    tmp_path, seed, monkeypatch
):
    """On the simulator, with fishing boats also counted as dark_small (P4's rule): the rule cuts the top-k drop-off
    sites that sit on fishing grounds, and the planted drop site stays a patrol candidate."""
    import detectors

    monkeypatch.setenv("NARCO_DATA", str(tmp_path / "data"))
    cfg = tmp_path / "config.yaml"
    shutil.copy(io.ROOT / "config.yaml", cfg)
    monkeypatch.setattr(io, "CONFIG_PATH", cfg)
    simulate(load(cfg)[0], seed)
    detectors.run_cells()
    names = [
        "aggregate/observed",
        "forecast/expected",
        "reference/cells",
        "reference/travel_hours",
        "match/events",
    ]
    fr = [io.read_stage(n) for n in names]
    T, cells = io.read_snapshot()["T"], io.read_stage("fuse/cells")
    truth = pd.read_parquet(io.truth_path())
    site = truth.loc[truth["kind"] == "drop", "cell_id"].iloc[0]
    inshore = fr[2].set_index("cell_id")["inshore_frac"]
    k = PARAMS["test_top_k"]

    def top(s):
        return s.sort_values(["S", "n_slowdowns"], ascending=False).head(k)

    with_rule = top(link._all(*fr, cells=cells, T=T)[0])
    monkeypatch.setattr(link, "_explained", lambda *a: None)
    without = top(link._all(*fr, cells=cells, T=T)[0])
    on_grounds = lambda s: int((inshore.loc[s["site_id"]] >= PARAMS["inshore_max"]).sum())
    assert on_grounds(with_rule) < on_grounds(without)
    assert site in set(with_rule["site_id"])

import numpy as np
import pandas as pd
import pytest

from match import slowdowns_from_presence

CELLS = pd.DataFrame({"cell_id": ["2000_0_0", "2000_1_0", "2000_2_0"], "exclusion": [False, True, False],
                      "x_m": [1000.0, 3000.0, 5000.0], "y_m": [1000.0] * 3})  # fmt: skip


def _era5(hs_by_cell, date="2026-11-03"):
    return pd.DataFrame(
        [{"cell_id": c, "date": date, "hs_max_m": h} for c, hs in hs_by_cell.items() for h in hs]
    )


@pytest.fixture(autouse=True)
def grid(monkeypatch):
    monkeypatch.setattr(
        "core.grid._origin", lambda: (0.0, 0.0)
    )  # cells 2000_0_0, 2000_1_0, ... at the origin


def test_presence_slowdowns_rules():
    pres = pd.DataFrame({
        "cell_id": ["2000_0_0", "2000_0_0", "2000_1_0", "2000_2_0", "2000_0_0", "2000_2_0"], "date": ["2026-11-03"] * 6,
        "vessel_type": ["cargo", "carrier", "cargo", "cargo", "fishing", "cargo"],
        "speed_bin": ["<2", "<2", "<2", "<2", "<2", "4-6"], "hours": [0.5, 0.25, 3.0, 1.0, 9.0, 4.0],
    })  # fmt: skip
    era5 = _era5(
        {"2000_0_0": [1.0, 2.0], "2000_1_0": [1.0], "2000_2_0": [3.0, 4.5]}
    )  # 2_0 is stormy that day
    ev = slowdowns_from_presence(pres, CELLS, era5)
    assert len(ev) == 1
    e = ev.iloc[0]
    assert (
        e["cell_id"] == "2000_0_0"
        and e["duration_min"] == 45
        and e["p"] == 1.0
        and e["ship_key"] is None
    )
    assert e["time_utc"] == pd.Timestamp("2026-11-03T12:00:00Z")
    assert (e["x_m"], e["y_m"]) == (1000.0, 1000.0)


def test_tanker_type_and_other_slow_labels_are_not_slowdowns():
    """#239: GFW presence has no tanker type; only the "<2" bin is slow (0-2 is not a label P2 writes)."""
    pres = pd.DataFrame({"cell_id": ["2000_0_0"] * 3, "date": "2026-11-03", "vessel_type": ["tanker", "cargo", "cargo"],
                         "speed_bin": ["<2", "2-4", "0-2"], "hours": 1.0})  # fmt: skip
    assert slowdowns_from_presence(pres, CELLS, _era5({"2000_0_0": [1.0]})).empty


def test_no_slowdown_events_inside_exclusion():
    rng = np.random.default_rng(0)
    n = 500
    pres = pd.DataFrame({"cell_id": rng.choice(CELLS["cell_id"], n), "date": "2026-11-03", "vessel_type": "cargo",
                         "speed_bin": "<2", "hours": rng.uniform(0.1, 3, n)})  # fmt: skip
    ev = slowdowns_from_presence(pres, CELLS, _era5({c: [1.0] for c in CELLS["cell_id"]}))
    assert len(ev) == 2 and "2000_1_0" not in set(ev["cell_id"])

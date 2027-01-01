"""Empty data roots and a config the engine can run on, for tests that go through stage files."""

import json
import re

import pytest
import shapely

from core import io
from core.config import load
from core.grid import gfw_spots

CURVE = {  # p_detect falls with wind only, so the length mix cannot change the answer
    "cutoff": "2026-11-01",
    "coef": {"const": {"b": 1.0}, "wind_ms": {"b": -0.5}},
}


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """Empty data and report roots, and a config whose length mix is filled in (it is null until #365)."""
    monkeypatch.setenv("NARCO_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NARCO_RAW", str(tmp_path / "raw"))
    monkeypatch.setenv("NARCO_REPORTS", str(tmp_path / "reports"))
    cfg = tmp_path / "config.yaml"
    text = io.CONFIG_PATH.read_text()
    assert "length_weights: null" in text
    assert "radar_source: gfw" in text
    text = text.replace("length_weights: null", "length_weights: [1, 1, 1, 1]")
    cfg.write_text(text.replace("radar_source: gfw", "radar_source: s1"))
    monkeypatch.setattr(io, "CONFIG_PATH", cfg)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "detect_prob.json").write_text(json.dumps(CURVE))
    return tmp_path


def one_known_layer(text: str) -> str:
    """config.yaml with all cargo hours in the cell as the only known layer; test_known_layers.py covers the real ones."""
    out, n = re.subn(
        r"(\n  known_layers:\n)(?:    .*\n)+", r"\1    ais_hours: [cargo, carrier]\n", text
    )
    assert n == 1
    return out


def region_holds_the_cells():
    """The tests' hand-made cells (2000_3_4 and around) lie just west of the real region: move its edge past them."""
    text = io.CONFIG_PATH.read_text()
    io.CONFIG_PATH.write_text(text.replace("lon_min: -10.6,", "lon_min: -10.7,"))


def open_sea_spots(cells, land=None):
    """reference/gfw_spots for hand-made cells, on GFW's grid inside the region; land is far away unless given."""
    cfg = load(io.CONFIG_PATH)[0]
    land = land or shapely.Point(0, 0).buffer(1)
    spots = gfw_spots(cells, land, cfg["region_bbox"], cfg["engine"]["gfw_grid_deg"])
    io.write_stage("reference/gfw_spots", spots, "simulated")
    return spots


@pytest.fixture(scope="session", autouse=True)
def worlds_have_one_layer(tmp_path_factory):
    """sim/worlds.py plants one cargo layer, ais_hours, so tests that read the config see that one."""
    path = tmp_path_factory.mktemp("config") / "config.yaml"
    path.write_text(one_known_layer(io.CONFIG_PATH.read_text()))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(io, "CONFIG_PATH", path)
        yield

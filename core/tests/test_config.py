import hashlib
from datetime import date

import pytest

from core.config import PATH, load, section, snapshot_date


def test_load_is_frozen_and_hashes_the_file(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seed: 1\nsplit: {embargo_days: 7}\nrange: [1, 2]\n")
    cfg, h = load(p)
    assert cfg["split"]["embargo_days"] == 7 and cfg["range"] == (1, 2)
    assert h == hashlib.sha256(p.read_bytes()).hexdigest()
    with pytest.raises(TypeError):
        cfg["seed"] = 2  # type: ignore[index]
    with pytest.raises(TypeError):
        cfg["split"]["embargo_days"] = 0  # type: ignore[index]


def test_repo_config_loads_and_origin_nests_cells():
    cfg, _ = load("config.yaml")
    assert cfg["x0"] % 10_000 == 0 and cfg["y0"] % 10_000 == 0
    assert cfg["split"]["embargo_days"] == 7


def test_section_is_frozen_and_names_a_missing_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("p4: {pixel_m: 10, band: [1, 2]}\n")
    s = section(load(p)[0], "p4")
    assert s["pixel_m"] == 10 and s["band"] == (1, 2) and dict(s) == {"pixel_m": 10, "band": (1, 2)}
    with pytest.raises(KeyError, match="p4.enl"):
        s["enl"]
    with pytest.raises(KeyError, match="p4.enl"):
        s.get("enl")  # no silent default: a key config.yaml lacks is an error
    with pytest.raises(TypeError):
        s["pixel_m"] = 20  # type: ignore[index]
    missing = "p5"  # a variable, so test_config_keys' scan does not flag this deliberate miss
    with pytest.raises(KeyError, match="p5"):
        section(load(p)[0], missing)


def test_snapshot_date_is_the_earliest_feed():
    m = {
        "latest": {
            "radar": "2026-11-25",
            "gfw_presence": "2026-11-24",
            "gfw_sar": "2026-11-22",
            "era5": "2026-11-23",
        }
    }
    assert snapshot_date(m) == date(2026, 11, 22)


def test_snapshot_date_needs_every_feed():
    with pytest.raises(KeyError):
        snapshot_date({"latest": {"radar": "2026-11-25"}})


def test_snapshot_file_round_trip(tmp_path, monkeypatch):
    from core import io

    monkeypatch.setenv("NARCO_DATA", str(tmp_path))
    m = {
        "latest": {
            "radar": "2026-11-25",
            "gfw_presence": "2026-11-24",
            "gfw_sar": "2026-11-22",
            "era5": "2026-11-23",
        }
    }
    io.write_snapshot(m)
    snap = io.read_snapshot()
    assert (
        snap["T"] == date(2026, 11, 22)
        and snap["gfw_presence"] == date(2026, 11, 24)
        and set(snap) == {"T", "radar", "gfw_presence", "gfw_sar", "era5"}
    )


def _area_config(tmp_path, box: str):
    p = tmp_path / "c.yaml"
    text = f"region_bbox: {{}}\nx0: 1\ny0: 2\nepsg: 3\nseed: 7\nareas: {{here: {box}}}\n"
    p.write_text(text)
    return p


def test_an_area_moves_the_grid_by_the_rule_west_cork_was_set_by(tmp_path, monkeypatch):
    real = load(PATH)[0]
    b = dict(real["region_bbox"])
    p = _area_config(tmp_path, str(b).replace("'", ""))
    home, plain = load(p)
    assert (home["x0"], home["epsg"]) == (1, 3)  # unset: the file as it stands
    monkeypatch.setenv("NARCO_AREA", "here")
    cfg, sha = load(p)
    assert dict(cfg["region_bbox"]) == b and cfg["seed"] == 7 and sha != plain
    assert [cfg[k] for k in ("epsg", "x0", "y0")] == [real[k] for k in ("epsg", "x0", "y0")]


def test_an_area_gets_its_own_utm_zone(tmp_path, monkeypatch):
    monkeypatch.setenv("NARCO_AREA", "here")
    east = _area_config(tmp_path, "{lon_min: 3.0, lon_max: 4.8, lat_min: 51.7, lat_max: 52.8}")
    assert load(east)[0]["epsg"] == 32631  # 0 to 6 degrees east
    monkeypatch.setenv("NARCO_AREA", "nowhere")
    with pytest.raises(ValueError, match="nowhere"):
        load(east)

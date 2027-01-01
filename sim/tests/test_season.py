import json

import pytest

from core import io
from core.config import load
from sim.tests import season


@pytest.fixture
def shelf(tmp_path, monkeypatch):
    """An empty shelf and roots, and a stand-in simulator that logs each real build."""
    monkeypatch.setenv("NARCO_TEST_SEASONS", str(tmp_path / "shelf"))
    log = tmp_path / "builds"
    log.touch()

    def fake(config, seed, regime="fixed"):
        with log.open("a") as f:
            f.write(f"{seed} {regime}\n")
        io.data_root().mkdir(parents=True)
        (io.data_root() / "season.txt").write_text(f"{seed} {regime}")

    monkeypatch.setattr(season.sim.simulate, "simulate", fake)

    def get(name, *args, config=None):
        monkeypatch.setenv("NARCO_DATA", str(tmp_path / name))
        monkeypatch.setenv("NARCO_RAW", str(tmp_path / f"{name}-raw"))
        season.simulate(config or load(io.CONFIG_PATH)[0], *args)
        return tmp_path / name / "season.txt"

    return get, log


def test_a_season_is_built_once_and_each_caller_gets_its_own_copy(shelf):
    get, log = shelf
    get("a", 1).write_text("changed by a test")
    assert get("b", 1).read_text() == "1 fixed"
    assert log.read_text() == "1 fixed\n"


def test_another_seed_regime_or_config_is_another_season(shelf, tmp_path, monkeypatch):
    get, log = shelf
    cfg = load(io.CONFIG_PATH)[0]
    get("a", 1)
    assert get("b", 2).read_text() == "2 fixed"
    assert get("c", 1, "null").read_text() == "1 null"
    get("d", 1, config={**cfg, "sim": {**cfg["sim"], "days": 5}})
    other = tmp_path / "config.yaml"
    other.write_text(io.CONFIG_PATH.read_text() + "\n# edited\n")
    monkeypatch.setattr(io, "CONFIG_PATH", other)
    get("e", 1, config=cfg)
    assert len(log.read_text().splitlines()) == 5


def test_real_downloads_are_still_refused(shelf, tmp_path):
    get, _ = shelf
    raw = tmp_path / "a-raw"
    raw.mkdir()
    (raw / "manifest.json").write_text(json.dumps({"files": {"x.nc": {"request": {}}}}))
    with pytest.raises(RuntimeError, match="real files"):
        get("a", 1)


def test_a_failed_build_leaves_no_season_and_no_lock(shelf, monkeypatch):
    get, _ = shelf
    good = season.sim.simulate.simulate

    def broken(*a):
        raise ValueError("broken")

    monkeypatch.setattr(season.sim.simulate, "simulate", broken)
    with pytest.raises(ValueError, match="broken"):
        get("a", 1)
    monkeypatch.setattr(season.sim.simulate, "simulate", good)
    assert get("b", 1).read_text() == "1 fixed"


def test_scored_refuses_a_fitted_signals_file(tmp_path, monkeypatch):
    monkeypatch.setenv("NARCO_REPORTS", str(tmp_path))
    (tmp_path / "signals.json").write_text("{}")
    with pytest.raises(ValueError, match="signals.json"):
        season.scored(load(io.CONFIG_PATH)[0], 1)


@pytest.mark.slow
def test_the_copy_equals_the_real_season(tmp_path, monkeypatch):
    """Byte for byte, stage files and raw/: what a test reads is what sim.simulate.simulate writes."""
    cfg = load(io.CONFIG_PATH)[0]
    files = []
    for name, make in (("real", season.sim.simulate.simulate), ("copy", season.simulate)):
        monkeypatch.setenv("NARCO_DATA", str(tmp_path / name / "data"))
        monkeypatch.setenv("NARCO_RAW", str(tmp_path / name / "raw"))
        make(cfg, 20261127)
        root = tmp_path / name
        files.append({p.relative_to(root): p for p in root.rglob("*") if p.is_file()})
    real, copy = files
    assert set(real) == set(copy) and len(real) > 50
    # a GeoPackage and the manifest carry their write time
    same = [p for p in real if p.suffix != ".gpkg" and p.name != "manifest.json"]
    assert all(real[p].read_bytes() == copy[p].read_bytes() for p in same)

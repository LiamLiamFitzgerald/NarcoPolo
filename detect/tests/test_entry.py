import json
import shutil

import numpy as np
import pandas as pd

from core import io
from core.config import load
from sim.tests.season import simulate


def _sim(tmp_path, monkeypatch):
    monkeypatch.setenv("NARCO_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NARCO_RAW", str(tmp_path / "raw"))  # never the repo's real raw/ (#331)
    cfg_path = tmp_path / "config.yaml"
    shutil.copy(io.ROOT / "config.yaml", cfg_path)
    monkeypatch.setattr(io, "CONFIG_PATH", cfg_path)
    simulate(load(cfg_path)[0], 20261127)


def _real(monkeypatch):
    real = lambda name: "real"
    monkeypatch.setattr(io, "read_provenance", real)


def _plant_in_a_calm_chip(ex: pd.DataFrame, db: float) -> tuple[str, float, float]:
    """A 2 x 2 px target `db` brighter than the speckle under it (both bands; chips store dB x 100) at the centre of
    the first simulator chip whose pass is calm there. Returns (pass_id, x_m, y_m) of the target's centre."""
    import rasterio

    from core.grid import FINE, cell_ids

    for js in sorted((io.raw_root() / "s1").glob("*.json")):
        pid = json.loads(js.read_text())["pass_id"]
        with rasterio.open(js.with_suffix(".tif"), "r+") as f:
            r, c = f.height // 2, f.width // 2
            x, y = f.transform @ (c + 1, r + 1)  # the corner shared by the 4 pixels
            calm = (
                ex["calm"] & (ex["pass_id"] == pid) & (ex["cell_id"] == cell_ids([x], [y], FINE)[0])
            )
            if calm.any():
                b = f.read().astype(np.int32)
                b[:, r : r + 2, c : c + 2] += round(db * 100)
                f.write(np.clip(b, -32768, 32767).astype(np.int16))
                return pid, x, y
    raise AssertionError("no simulator chip is calm at its centre")


def test_real_detect_runs_the_detector_on_the_simulators_chips(tmp_path, monkeypatch):  # #436
    """detect.run()'s real path on simulated raw/s1: p_boat refitted from validate/pboat_training, then CFAR on
    every calm chip pass. Only the reference masks are stubbed (the simulator writes none; its chips are sea)."""
    import detect
    import detect.pboat
    import detect.pipeline

    _sim(tmp_path, monkeypatch)
    chips = {json.loads(js.read_text())["pass_id"] for js in (io.raw_root() / "s1").glob("*.json")}
    ex = io.read_stage("coverage/exposure")
    ex["calm"] = ex["calm"].astype(bool) & ex["pass_id"].isin(
        chips
    )  # a calm pass needs a scene (#428)
    pid, x, y = _plant_in_a_calm_chip(ex, 20)
    io.write_stage("coverage/exposure", ex, "simulated")
    monkeypatch.setattr(
        detect.pipeline, "_read_masks", lambda meta, shape: (np.zeros(shape, bool),) * 2
    )
    fits, fit = [], detect.pboat.fit_pboat

    def spy(*a):
        fits.append(fit(*a))
        return fits[-1]

    monkeypatch.setattr(detect.pboat, "fit_pboat", spy)
    _real(monkeypatch)
    detect.run()
    assert set(fits[0].logit.params.index) >= {
        "peak_ratio_vv_db",
        "wind_ms",
    }  # wind joined from exposure
    det = io.read_stage("detect/detections")
    assert set(det["pass_id"]) <= chips and det["p_boat"].between(0, 1).all()
    hit = det[(det["pass_id"] == pid) & (np.hypot(det["x_m"] - x, det["y_m"] - y) <= 15)]
    assert len(hit) == 1 and hit["size_class"].iloc[0] == "small" and not hit["ghost"].iloc[0]


def test_real_detect_without_pboat_training_names_the_step(tmp_path, monkeypatch):  # #430
    import pytest

    import detect

    monkeypatch.setenv("NARCO_DATA", str(tmp_path))
    _real(monkeypatch)
    with pytest.raises(FileNotFoundError, match="--steps validate.injection"):
        detect.run()


def test_real_match_writes_dark_small_and_presence_slowdowns(tmp_path, monkeypatch):
    import match
    from match._common import CFG

    _sim(tmp_path, monkeypatch)
    # the simulator labels the slow bin "0-2" and types cargo/tanker; real GFW is "<2" and cargo/carrier (#239)
    over = {"presence_slow_bins": ["0-2"], "presence_vessel_types": ["cargo", "tanker"]}
    monkeypatch.setattr(CFG, "_block", {**CFG, **over})  # CFG is read-only (#425)
    _real(monkeypatch)
    match.run()
    ev = io.read_stage("match/events")
    assert {"dark_small", "slowdown"} <= set(ev["event_type"])
    slow = ev[ev["event_type"] == "slowdown"]
    assert slow["duration_min"].gt(0).all() and slow["ship_key"].isna().all()
    assert not ev[ev["event_type"] == "dark_small"]["matched"].any()
    assert ev["ais_checked"].all()  # the simulator's GFW SAR has scene_id, so matching ran (#435)
    # #344: every unmatched medium detection is also a dark_medium event, and stays in dark_small
    dets = io.read_stage("detect/detections")
    medium = set("dark_medium-" + dets.loc[dets["size_class"] == "medium", "det_id"])
    dm = ev[ev["event_type"] == "dark_medium"]
    ds = set(ev.loc[ev["event_type"] == "dark_small", "event_id"])
    assert len(dm) and set(dm["event_id"]) <= medium and not dm["matched"].any()
    assert set(dm["event_id"].str.replace("dark_medium-", "dark_small-")) <= ds


def test_real_match_on_gridded_gfw_marks_dark_events_ais_not_checked(tmp_path, monkeypatch):  # #435
    """Real GFW SAR comes gridded (ingest.gfw: scene_id null): no dark event may claim it was AIS-checked."""
    import match

    _sim(tmp_path, monkeypatch)
    path = io.raw_root() / "gfw_sar.parquet"
    pd.read_parquet(path).assign(scene_id=None).to_parquet(path)
    _real(monkeypatch)
    match.run()
    ev = io.read_stage("match/events")
    dark = ev[ev["event_type"].isin(["dark_small", "dark_medium"])]
    assert len(dark) and not dark["ais_checked"].any() and not dark["matched"].any()
    assert ev.loc[ev["event_type"] == "slowdown", "ais_checked"].all()

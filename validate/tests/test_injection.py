import importlib
import shutil
import types

import numpy as np
import pandas as pd
import pytest

from core import io
from core.config import load
from sim.simulate import simulate
from validate.injection import COLUMNS, _add_spot, injection_test


@pytest.mark.parametrize("db", [3.0, 10.0, 15.0])
def test_spot_is_added_in_linear_power(db):
    img = np.full((21, 21), 0.01)
    _add_spot(img, 10, 10, db, 0.01)
    assert img[10, 10] / 0.01 == pytest.approx(
        10 ** (db / 10)
    )  # dB arithmetic would give 0.01 + db
    assert img.argmax() == 10 * 21 + 10
    # sigma = 1 px: a neighbour gets exp(-1/2) of the added power
    assert (img[10, 11] - 0.01) / (img[10, 10] - 0.01) == pytest.approx(np.exp(-0.5))


def test_empty_frame_without_p4_detector(monkeypatch):
    real = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: types.ModuleType(name) if name.startswith("detect") else real(name),
    )
    t = injection_test(["x"], [3.0], 2, 1)
    assert list(t.columns) == COLUMNS and t.empty


def _has_run_pass() -> bool:
    try:
        return hasattr(importlib.import_module("detect.pipeline"), "run_pass")
    except ImportError:
        return False


@pytest.fixture(scope="module")
def pass_ids(tmp_path_factory):
    if not _has_run_pass():
        pytest.skip("P4's detect.pipeline.run_pass is not on integration yet")
    tmp = tmp_path_factory.mktemp("inj")
    mp = pytest.MonkeyPatch()
    mp.setenv("NARCO_DATA", str(tmp / "data"))
    mp.setenv("NARCO_RAW", str(tmp / "raw"))
    cfg = tmp / "config.yaml"
    shutil.copy(io.ROOT / "config.yaml", cfg)
    mp.setattr(io, "CONFIG_PATH", cfg)
    simulate(load(cfg)[0], 20261127)
    yield sorted(p.stem for p in (tmp / "raw" / "s1").glob("*.json"))[:3]
    mp.undo()


def test_recall_rises_with_brightness_and_is_deterministic(pass_ids):
    levels = [3.0, 6.0, 10.0, 15.0]
    t = injection_test(pass_ids, levels, 10, 7)
    assert list(t.columns) == COLUMNS and t["brightness_db"].tolist() == levels
    assert t["recall"].is_monotonic_increasing
    assert t["recall"].iloc[-1] > t["recall"].iloc[0]
    assert (t["false_alarms_per_km2"] >= 0).all()
    print(t.to_string())
    assert injection_test(pass_ids, levels, 10, 7).equals(t)


def test_injection_writes_labelled_training_candidates(pass_ids, monkeypatch):  # #209
    pipeline = importlib.import_module("detect.pipeline")
    real = pipeline.run_pass

    def plus_far_candidate(
        *a, **kw
    ):  # the simulated chips have no clutter false alarms: add one 10 km away
        c = real(*a, **kw)
        return pd.concat([c, c.iloc[[0]].assign(row=-1000, col=-1000)], ignore_index=True)

    monkeypatch.setattr(pipeline, "run_pass", plus_far_candidate)
    t = injection_test(pass_ids, [15.0], 10, 7)
    tr = io.read_stage("validate/pboat_training")
    assert set(tr["pass_id"]) <= set(pass_ids)
    assert (~tr["label"]).sum() == len(pass_ids)  # exactly the far candidates are negatives
    assert tr["label"].sum() >= round(
        t["recall"].iloc[0] * 10 * len(pass_ids)
    )  # every recovered spot

    # #429: a second brightness level reruns the same chips; its far candidates are the same negatives, kept once,
    # while its spots are new positives
    t2 = injection_test(pass_ids, [15.0, 15.0], 10, 7)
    tr2 = io.read_stage("validate/pboat_training")
    assert (~tr2["label"]).sum() == len(pass_ids)
    assert tr2["label"].sum() >= round(t2["recall"].sum() * 10 * len(pass_ids))


def test_run_keeps_the_simulators_training_file(pass_ids):  # #430: make all's step on the simulator
    from validate import injection

    before = io.read_stage("validate/pboat_training")
    injection.run()
    pd.testing.assert_frame_equal(io.read_stage("validate/pboat_training"), before)


def test_run_on_real_data_runs_the_injection_test_from_config(tmp_path, monkeypatch):  # #430
    from validate import injection

    monkeypatch.setenv("NARCO_RAW", str(tmp_path))
    (tmp_path / "s1").mkdir()
    for p in ("b", "a", "c"):
        (tmp_path / "s1" / f"{p}.json").write_text("{}")
    monkeypatch.setattr(io, "read_provenance", lambda name: "real")
    seen = []
    monkeypatch.setattr(injection, "injection_test", lambda *a: seen.append(a))
    injection.run()
    cfg = load(io.CONFIG_PATH)[0]
    v = cfg["validate"]
    want = ["a", "b", "c"][: v["injection_passes"]]
    assert seen == [
        (want, list(v["injection_brightness_db"]), v["injection_n_per_pass"], cfg["seed"])
    ]

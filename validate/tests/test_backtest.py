import shutil

import numpy as np
import pytest

from core import io
from core.config import load
from sim.tests.season import simulate
from validate.backtest import COLUMNS, backtest


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bt")
    mp = pytest.MonkeyPatch()
    mp.setenv("NARCO_DATA", str(tmp / "data"))
    mp.setenv("NARCO_RAW", str(tmp / "raw"))
    cfg = tmp / "config.yaml"
    shutil.copy(io.ROOT / "config.yaml", cfg)
    mp.setattr(io, "CONFIG_PATH", cfg)
    simulate(load(cfg)[0], 20261127)
    yield cfg
    mp.undo()


@pytest.mark.slow
@pytest.mark.parametrize("event_type", ["slowdown", "dark_small"])
def test_one_row_per_model_with_finite_skill_range(world, event_type):
    t = backtest(event_type)
    assert list(t.columns) == COLUMNS and set(t["model"]) == {"ewma", "glm"}
    assert (t["event_type"] == event_type).all()
    assert np.isfinite(
        t[["mean", "min", "max"]].to_numpy()
    ).all()  # infinite deviance (zero forecasts, #58) fails here
    assert ((t["min"] <= t["mean"]) & (t["mean"] <= t["max"])).all()
    assert t["chosen"].sum() == 1  # the baseline make all would use, not a forced one (#427)


@pytest.mark.slow
def test_chosen_row_is_the_pipelines_choice(world):
    """#427: backtest marks the model forecast_all picks, here fixed by config forecast.model_by_type, not a
    forced EWMA."""
    text = world.read_text()
    assert "model_by_type: auto" in text
    world.write_text(text.replace("model_by_type: auto", "model_by_type: {slowdown: glm}", 1))
    try:
        t = backtest("slowdown", n_folds=2)
    finally:
        world.write_text(text)
    assert t.loc[t["chosen"].astype(bool), "model"].tolist() == ["glm"]


@pytest.mark.slow
def test_skill_is_a_real_comparison_not_a_broken_one(world):
    # constant per-cell rates make the flat baseline the true model, so skill > 0 is a real-data criterion only
    # (DECISIONS 27 Nov 19:20, #437); the slowdown skill sits below 0 but is a finite comparison
    t = backtest("slowdown")
    assert np.isfinite(t["mean"]).all() and (t["mean"] < 1).all()  # 1 = flat deviance infinite
    assert (
        t["max"] - t["min"] > 0
    ).all()  # folds differ: a real per-fold comparison, not a constant

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
def test_python_m_sim_writes_the_stage_files(tmp_path):
    env = {**os.environ, "NARCO_DATA": str(tmp_path)}
    subprocess.run(
        [sys.executable, "-m", "sim"], cwd=ROOT, env=env, check=True, capture_output=True
    )
    assert (tmp_path / "aggregate" / "observed.parquet").exists()
    assert (tmp_path / "sim" / "truth.parquet").exists()


def test_make_all_names_the_first_module_without_run(monkeypatch):
    """Uses stand-in modules so the test holds whichever real modules have run() yet (#96)."""
    import types

    import pytest

    from scripts.run_all import main

    calls = []
    ready = types.ModuleType("fake_ready")
    ready.run = lambda: calls.append("fake_ready")  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, "fake_ready", ready)
    monkeypatch.setitem(sys.modules, "fake_missing", types.ModuleType("fake_missing"))
    monkeypatch.setitem(sys.modules, "fake_after", ready)

    with pytest.raises(SystemExit, match="'fake_missing' has no run()"):
        main(["fake_ready", "fake_missing", "fake_after"])
    assert calls == ["fake_ready"]


@pytest.mark.parametrize("present", [True, False])
def test_make_demo_reuses_the_report_and_never_validates(tmp_path, monkeypatch, capsys, present):
    import validate.checks
    from scripts import demo

    monkeypatch.setenv("NARCO_REPORTS", str(tmp_path))
    if present:
        (tmp_path / "validation.json").write_text('{"mode": "full"}')
    monkeypatch.setattr(validate.checks, "run", lambda *a, **k: pytest.fail("demo ran validate"))
    calls = []
    demo.main(run=lambda: calls.append("all"))
    out = capsys.readouterr().out
    assert calls == ["all"]  # make all, which ends with export
    assert (demo.MISSING not in out) if present else (demo.MISSING in out)
    assert (tmp_path / "validation.json").exists() == present  # left as it was


def test_run_all_steps_runs_only_the_named_steps_in_order(monkeypatch):  # #430
    import types

    from scripts import run_all

    calls = []
    for name in ("detect", "match"):
        mod = types.ModuleType(name)
        mod.run = lambda name=name: calls.append(name)  # pyright: ignore[reportAttributeAccessIssue]
        monkeypatch.setitem(sys.modules, name, mod)
    assert run_all.parse(["--steps", "detect,match"]) == ["detect", "match"]
    assert run_all.parse([]) == run_all.STEPS
    run_all.main(run_all.parse(["--steps", "detect,match"]))
    assert calls == ["detect", "match"]
    with pytest.raises(SystemExit):
        run_all.parse(["--steps", "detect,nope"])


def test_make_all_writes_pboat_training_before_detect():  # #430
    from scripts.run_all import STEPS

    assert STEPS.index("coverage") < STEPS.index("validate.injection") < STEPS.index("detect")

"""Simulated seasons shared by the tests of one pytest run, all xdist workers included (#596).

`simulate` replaces sim.simulate.simulate in a test: the first call with a config, seed and regime builds the season
for real, later calls copy its files. Every caller gets its own copy, so a test may change its files freely.
The simulator's own tests (sim/tests) call the real one: a copy would make "same seed, same files" true by itself."""

import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import pytest

import sim.simulate
from core import io
from core.config import Config
from sim.raw import _refuse_real_raw

ROOTS = {"NARCO_DATA": "data", "NARCO_RAW": "raw", "NARCO_REPORTS": "reports"}
WAIT_S = 600  # give up on another worker's build: it was killed before it could release its lock


def simulate(config: Config, seed: int, regime: str = "fixed") -> None:
    """sim.simulate.simulate, built once per run."""
    _refuse_real_raw()  # the real one's guard, which a copy would skip
    _shared("raw", config, seed, regime, lambda: sim.simulate.simulate(config, seed, regime))


def scored(config: Config, seed: int) -> None:
    """simulate, then detectors.run_cells and fuse.run on its files, built once per run."""
    import detectors
    import fuse

    if (Path(os.environ["NARCO_REPORTS"]) / "signals.json").exists():
        raise ValueError("fuse.run would read this signals.json: run it in the test instead")

    def build() -> None:
        simulate(config, seed)
        detectors.run_cells()
        fuse.run()

    _refuse_real_raw()
    _shared("scored", config, seed, "fixed", build)


def _shared(kind: str, config: Config, seed: int, regime: str, build: Callable[[], None]) -> None:
    """Copy the season into the caller's NARCO_* roots, after building it if no worker has yet."""
    # the config file counts too: core.io stamps every stage file with a hash of it
    what = [kind, io._plain(config), io.CONFIG_PATH.read_text(), seed, regime]
    key = hashlib.sha256(json.dumps(what, sort_keys=True, default=str).encode()).hexdigest()
    shelf = Path(os.environ["NARCO_TEST_SEASONS"])  # set by core.tests.isolation
    shelf.mkdir(parents=True, exist_ok=True)
    done, lock = shelf / key, shelf / f"{key}.lock"
    give_up = time.monotonic() + WAIT_S
    while not done.exists():
        try:
            lock.mkdir()
        except FileExistsError:
            if time.monotonic() > give_up:
                raise TimeoutError(f"{lock} is still held after {WAIT_S} s") from None
            time.sleep(0.1)
            continue
        try:
            if not done.exists():  # it may have been finished just before we took the lock
                tmp = Path(tempfile.mkdtemp(dir=shelf))
                with pytest.MonkeyPatch.context() as mp:
                    for var, sub in ROOTS.items():
                        mp.setenv(var, str(tmp / sub))
                    build()
                tmp.rename(done)
        finally:
            lock.rmdir()
    for var, sub in ROOTS.items():
        if (done / sub).exists():
            shutil.copytree(done / sub, os.environ[var], dirs_exist_ok=True)

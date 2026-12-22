"""The looks table: built from the simulator's stage files, one row per looked cell-day, none for unlooked days."""

from datetime import date

import pytest

from core.schemas import check
from core.split import Split
from engine.looks import build

stub = pytest.mark.xfail(
    raises=NotImplementedError, strict=True, reason="stub until its #481 fill issue lands"
)


@stub
def test_missing_stage_file_fails_loudly():
    """No coverage/exposure in the (empty, per-test) data root: raise, never return an empty table."""
    with pytest.raises(FileNotFoundError):
        build(Split(cutoff=date(2026, 11, 1)))


@stub
@pytest.mark.slow
def test_simulated_season_gives_valid_looks_without_unlooked_days():
    import subprocess
    import sys
    from datetime import timedelta

    from core.config import PATH, load
    from core.io import read_stage

    subprocess.run(
        [sys.executable, "-m", "sim"], check=True
    )  # `make sim`: raw/ and stages up to forecast/expected
    start = date.fromisoformat(load(PATH)[0]["sim"]["start_date"])
    looks = check("engine/looks", build(Split(cutoff=start + timedelta(days=60))))
    exposure = read_stage("coverage/exposure")
    looked = set(zip(exposure["cell_id"], exposure["time_utc"].dt.date))
    assert set(zip(looks["cell_id"], looks["date"])) <= looked

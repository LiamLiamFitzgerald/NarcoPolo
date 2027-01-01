import json

import pytest

from core import io
from core.config import load
from validate.train import fit_site_model, site_model_path


@pytest.mark.slow
def test_model_file_matches_what_fuse_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("NARCO_DATA", str(tmp_path))
    m = fit_site_model(["fixed"], [1, 2])
    on_disk = json.loads(site_model_path().read_text())
    assert on_disk == m and m["rung"] in (0, 1)  # fuse applies rungs 0 and 1 only
    keys = {
        "rung",
        "features",
        "weights",
        "intercept",
        "config_hash",
        "metrics",
        "seeds",
        "regimes",
    }
    assert keys <= set(m) <= keys | {"params"}
    assert m["config_hash"] == load(io.CONFIG_PATH)[1]  # the config the run read

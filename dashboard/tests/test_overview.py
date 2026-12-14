"""The Overview screens (ops.js): map projection and layout (#495-#497, #505-#507, #517-#519, #527)."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

DASH = Path(__file__).parents[1]
SNAP = json.loads((DASH / "snapshot.json").read_text())


def _node(js: str) -> str:
    # the node binary that ships with basedpyright (dev dependency), so no new tool
    return subprocess.run(
        [sys.executable, "-m", "nodejs_wheel", "-e", js], capture_output=True, text=True, check=True
    ).stdout


def test_grid_cells_are_drawn_the_same_width_at_the_top_and_the_bottom():
    # #527: the simulator's 5 km UTM cells, bottom and top row of one column, as the Overview projects them
    geom = SNAP["cells"]["geometry"]
    rows = {int(k.split("_")[2]) for k in geom}
    lo, hi = min(rows), max(rows)
    cols = sorted(
        int(k.split("_")[1])
        for k in geom
        if k.endswith(f"_{lo}") and f"5000_{k.split('_')[1]}_{hi}" in geom
    )
    pairs = [
        (geom[f"5000_{c}_{lo}"], geom[f"5000_{c}_{hi}"])
        for c in (cols[0], cols[len(cols) // 2], cols[-1])
    ]
    meta = SNAP["meta"]["region"]
    js = (
        "globalThis.window = { NPU: {} };"
        + (DASH / "ops.js").read_text()
        + f"const {{ P, inv }} = window.NPOPS.projection({(meta['lon_min'] + meta['lon_max']) / 2}, {(meta['lat_min'] + meta['lat_max']) / 2});"
        + "const w = b => P(b[2], b[1])[0] - P(b[0], b[1])[0];"
        + f"console.log(JSON.stringify({{ w: {json.dumps(pairs)}.map(([a, b]) => [w(a), w(b)]),"
        + " back: inv(...P(-10.5, 55.2)) }));"
    )
    out = json.loads(_node(js))
    for (bottom, top), (gb, gt) in zip(out["w"], pairs, strict=True):
        assert top == pytest.approx(bottom, rel=0.01)
        # the old one-stretch drawing scaled longitude alone: these cells differ by far more than 1% that way
        assert (gt[2] - gt[0]) / (gb[2] - gb[0]) > 1.05
    assert out["back"] == pytest.approx(
        [-10.5, 55.2], abs=1e-9
    )  # clicks and zooms land where they point


def _playwright_node() -> list[str] | None:
    node = shutil.which("node")
    if node is None:
        return None
    probe = subprocess.run(
        [node, "-e", "require('playwright')"], check=False, capture_output=True, cwd=DASH / "tests"
    )
    return [node] if probe.returncode == 0 else None


@pytest.mark.slow
def test_overview_layout_in_a_browser():
    # #495-#497, #505-#507, #517-#519 at 1440x900 and 390x844, both services, on the simulator snapshot
    node = _playwright_node()
    if node is None:
        pytest.skip(
            "needs Node with Playwright and Chromium (NODE_PATH may point at a global install)"
        )
    run = subprocess.run(
        [*node, str(DASH / "tests" / "check_overview.mjs"), str(DASH / "snapshot.json")],
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr or run.stdout

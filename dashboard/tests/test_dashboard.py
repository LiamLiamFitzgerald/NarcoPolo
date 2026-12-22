import http.server
import json
import re
import subprocess
import sys
import threading
import urllib.request
from itertools import pairwise
from pathlib import Path

import pytest

from core.schemas import SCHEMAS
from dashboard import app
from dashboard.app import Api

HTML = (Path(__file__).parents[1] / "index.html").read_text()
SPEC_FUNCTIONS = [
    "loadSnapshot", "project", "drawBasemap", "drawHeatmap", "hatchUnobserved",
    "drawOverlays", "drawSiteList", "drawPlan", "drawValidation", "drawBanner", "onWeekChange",
]  # fmt: skip


def test_every_spec_function_is_defined():
    for name in SPEC_FUNCTIONS:
        assert re.search(rf"(async )?function {name}\(", HTML), name


# The page and every script it loads (#441), but not the vendored three.js.
PAGE = {"index.html": HTML} | {
    p.name: p.read_text() for p in sorted((Path(__file__).parents[1]).glob("*.js"))
}
# statistics, distances and bearings (log10 too); the browser only sorts, adds up export's hours and formats
COMPUTE = re.compile(r"Math\.(log\w*|exp\w*|sqrt|cbrt|pow|asin|acos|atan2?)\b|\.reduce\(")
# map zoom only (wheel steps and the fly-to easing), not a statistic
ALLOWED = {("ops.js", "Math.pow")}


def test_page_loads_nothing_from_the_internet():
    for name, src in PAGE.items():
        assert not re.search(r"https?://(?!www\.w3\.org/2000/svg)", src), name
        assert name == "index.html" or not re.search(r"fetch\(|XMLHttpRequest", src), name


def test_page_computes_no_scores():
    # the browser may sort and format; it must not derive any statistic (docs/specs/P7.md, #441)
    assert {"index.html", "ops.js", "planner.js", "reports.js", "map3d.js", "util.js"} <= set(PAGE)
    found = {(n, m.group(0).rstrip("(")) for n, src in PAGE.items() for m in COMPUTE.finditer(src)}
    assert found <= ALLOWED, found - ALLOWED
    assert COMPUTE.search("Math.log10(x)") and COMPUTE.search(
        "Math.atan2(y, x)"
    )  # the regex catches them


def test_planner_uses_patrols_hours_not_its_own_distances():
    # #441: no straight-line ship legs or hard-coded speeds; the legs are meta.planner's hours
    src = PAGE["planner.js"]
    assert "meta.planner" in src and "S.P.hours[S.asset]" in src
    assert not re.search(r"km/h|\b250\b|speed:", src)


def test_reports_say_where_they_are_kept_and_claim_no_sharing():
    for name, src in PAGE.items():
        assert not re.search(r"shared with coastal security", src, re.IGNORECASE), name
    assert "Saved on this device" in PAGE["reports.js"]


def test_shared_helpers_load_before_the_scripts_that_use_them():
    files = re.search(r"const EXTRA_FILES = \[(.*?)\];", HTML).group(1)  # pyright: ignore[reportOptionalMemberAccess]
    names = re.findall(r'"([^"]+)"', files)
    assert names.index("util.js") < min(
        names.index(f) for f in ("reports.js", "planner.js", "ops.js")
    )
    for f in ("ops.js", "planner.js", "reports.js", "map3d.js"):
        assert "window.NPU" in PAGE[f] and "const esc = " not in PAGE[f], f


def test_site_list_ranks_by_p_site_then_s():
    # D1 (#176): p_site ranks sites, S breaks ties; sites without p_site follow, by S
    src = re.search(r"function siteOrder\(.*?\n\}\n", HTML, re.DOTALL)
    assert src, "siteOrder not found"
    sites = [
        {"id": "a", "p_site": 0.2, "S": 9.0},
        {"id": "b", "p_site": 0.8, "S": 1.0},
        {"id": "c", "p_site": 0.8, "S": 5.0},
        {"id": "d", "S": 7.0},
        {"id": "e", "p_site": None, "S": 8.0},
    ]
    js = (
        src.group(0)
        + f"console.log(JSON.stringify({json.dumps(sites)}.sort(siteOrder).map(s => s.id)))"
    )
    # the node binary that ships with basedpyright (dev dependency), so no new tool
    out = subprocess.run(
        [sys.executable, "-m", "nodejs_wheel", "-e", js], capture_output=True, text=True, check=True
    ).stdout
    assert json.loads(out) == ["c", "b", "a", "e", "d"]


def test_main_falls_back_to_the_browser_without_pywebview(monkeypatch):
    called = []
    monkeypatch.setitem(sys.modules, "webview", None)  # makes `import webview` raise ImportError
    monkeypatch.setattr(app, "_browser", lambda: called.append(1))
    app.main()
    assert called == [1]


def test_api_serves_the_snapshot_file(tmp_path):
    p = tmp_path / "snapshot.json"
    p.write_text(json.dumps({"meta": {"data_label": "simulated"}}))
    assert Api(p).get_snapshot()["meta"]["data_label"] == "simulated"


def test_only_the_shipped_snapshot_is_marked_as_demo_data(tmp_path):
    p = tmp_path / "snapshot.json"
    p.write_text(json.dumps({"meta": {"data_label": "real"}}))
    assert "demo" not in Api(p).get_snapshot()["meta"]
    shipped = Api(app.HERE / "snapshot.json").get_snapshot()["meta"]
    assert shipped["demo"] is True and shipped["data_label"] == "simulated"  # #440


def test_page_shows_a_demo_badge_for_the_shipped_snapshot():
    assert "if (snap.meta.demo)" in HTML and '"Demo data"' in HTML and "#banner .demo" in HTML


def test_shipped_snapshot_has_no_layer_that_export_does_not_write():
    assert "radar" not in json.loads((app.HERE / "snapshot.json").read_text())["cells"]  # #440
    for f in ("index.html", "ops.js", "map3d.js"):  # no page reads a layer export never writes
        assert "cells.radar" not in (app.HERE / f).read_text(), f


@pytest.mark.parametrize("asset", ["ship", "aircraft"])
def test_shipped_plan_reads_one_length_on_every_screen(asset):
    # #512: the Briefing tile (meta.figures), the route card (last stop's at_h, len - 2 stops) and the
    # Overview and Patrol plan (planner.js adds meta.planner's hours over plan[1:-1] and back) must agree
    snap = json.loads((app.HERE / "snapshot.json").read_text())
    st, pl = snap["plan"][asset], snap["meta"]["planner"]
    assert (
        st[0]["id"] == st[-1]["id"] == "base"
    )  # as patrol writes it: planner.js drops the last stop
    at = {k: i for i, k in enumerate(pl["keys"])}
    keys = ["base", *(f"{s.get('lens', 'dropoff')}:{s['id']}" for s in st[1:-1]), "base"]
    hours = pl["hours"][asset]
    total = sum(hours[at[a]][at[b]] for a, b in pairwise(keys)) + sum(s["dwell_h"] for s in st)
    tile, card = snap["meta"]["figures"][f"{asset}_h"], st[-1]["at_h"]
    assert tile == card and round(total, 1) == round(card, 1)
    assert tile <= snap["meta"]["figures"][f"{asset}_budget_h"]


def test_site_counts_agree_and_say_what_they_count():
    # #514: Overview counts the drop-off sites in the snapshot, Briefing and Places read export's figures
    snap = json.loads((app.HERE / "snapshot.json").read_text())
    f, drop = snap["meta"]["figures"], [s for s in snap["sites"] if s["lens"] == "dropoff"]
    assert len(drop) == f["candidates"] == min(snap["meta"]["top_sites"], f["sites"])
    assert f["flagged"] == sum(s["bh_flag"] for s in drop)  # flagged sites rank first; here none is
    assert (
        "sites in all" not in HTML and "(of ${scored} sites scored)" in HTML
    )  # not snap.sites.length (both lenses)
    assert "${f.flagged} significant" in HTML


def test_about_names_both_week_ranges():
    # #515: the briefing's map weeks (T's week and the 3 before) and the Overview's timeline are different ranges
    snap = json.loads((app.HERE / "snapshot.json").read_text())
    tl = snap["cells"]["timeline"]["weeks"]
    assert snap["meta"]["weeks"] == [w["id"] for w in tl if w["kind"] == "past"][-4:]
    assert {w["kind"] for w in tl} == {"past", "forecast"}
    assert (
        '["Map weeks (Briefing)", m.weeks' in HTML
        and '["Overview timeline", `past ${span("past")}' in HTML
    )
    assert '"Weeks shown"' not in HTML


def test_snapshot_path_follows_the_data_root(monkeypatch, tmp_path):
    monkeypatch.setenv("NARCO_DATA", str(tmp_path))
    assert (
        app._snapshot_path() == app.HERE / "snapshot.json"
    )  # nothing built yet: the shipped snapshot
    (tmp_path / "export").mkdir()
    (tmp_path / "export" / "snapshot.json").write_text("{}")
    assert app._snapshot_path() == tmp_path / "export" / "snapshot.json"


def test_fallback_server_serves_the_page_and_the_snapshot(tmp_path):
    snap = tmp_path / "snapshot.json"
    snap.write_text('{"meta": {"data_label": "real"}}')
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), app._handler(snap)) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_port}"
        assert (
            json.load(urllib.request.urlopen(f"{base}/snapshot.json"))["meta"]["data_label"]
            == "real"
        )
        assert b"drawBanner" in urllib.request.urlopen(f"{base}/index.html").read()
        srv.shutdown()


def test_fallback_server_marks_the_shipped_snapshot_as_demo_data():
    with http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), app._handler(app.HERE / "snapshot.json")
    ) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_port}/snapshot.json"
        assert json.load(urllib.request.urlopen(url))["meta"]["demo"] is True
        srv.shutdown()


# The Material Design theme (#249) must not break the demo rules: one offline file, colours only in
# the token block, every theme defines every token, and the data label always has its own style.
SIZE_BUDGET = 150_000  # bytes, no data; raised from 100 KB for the five briefing screens and seven charts (#318, #276): about 103 KB
# 3-character hex needs a letter, so issue references such as #176 are not colours
HEX = re.compile(r"#[0-9a-fA-F]{6}\b|#(?=[0-9]*[a-fA-F])[0-9a-fA-F]{3}\b")


def _token_block() -> tuple[str, str]:
    start, end = HTML.index("/* tokens:start"), HTML.index("/* tokens:end */")
    return HTML[start:end], HTML[:start] + HTML[end:]


def test_page_stays_small_and_loads_nothing_external():
    assert len(HTML.encode()) < SIZE_BUDGET
    assert not re.search(r"<link\b|@import|url\(\s*['\"]?https?:|<script[^>]+src=", HTML)


def test_every_colour_lives_in_the_token_block():
    tokens, rest = _token_block()
    assert HEX.search(tokens)
    assert not HEX.findall(rest), "use a token (var(--...)) instead of a colour literal"
    assert not re.search(r"\brgba?\(|\bhsla?\(", rest)


def test_light_and_dark_define_the_same_tokens():
    tokens, _ = _token_block()
    light, dark = tokens.split(':root[data-mode="dark"]')
    names = lambda block: set(re.findall(r"(--[\w-]+)\s*:", block))
    assert names(light) == names(dark) and len(names(light)) > 40


def test_each_data_label_has_its_own_fixed_style():
    for label in ("simulated", "real", "mixed"):
        assert f'#banner[data-label="{label}"]' in HTML
    tokens, _ = _token_block()
    light, dark = tokens.split(':root[data-mode="dark"]')
    for label in ("simulated", "real", "mixed"):  # the label colours are the same in both themes
        colour = [re.findall(rf"--label-{label}:\s*(#\w+)", block) for block in (light, dark)]
        assert colour[0] == colour[1] and len(colour[0]) == 1


def test_motion_and_hatching_rules_are_kept():
    assert "prefers-reduced-motion: reduce" in HTML
    assert (
        ".cell.hatched { fill: url(#hatch); }" in HTML
    )  # unobserved is a pattern, never a scale step


# Words before numbers (#315): no sentence on the page may claim more than the system knows.
BANNED = re.compile(r"\b(detected|suspect vessels?|confirmed|smuggling detected)\b", re.IGNORECASE)


def test_phrases_live_in_one_block_and_use_the_fixed_vocabulary():
    start, end = HTML.index("// phrases:start"), HTML.index("// phrases:end")
    block = HTML[start:end]
    assert "const PHRASES = {" in block and "worth checking" in block.lower()
    # every quoted string in the page's script and every visible text node, not only the phrase block
    script = HTML[HTML.index("<script>\n// Plain JavaScript") :]
    strings = re.findall(r"\"((?:[^\"\\\n]|\\.)*)\"|`((?:[^`\\]|\\.)*)`", script)
    text = re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", HTML, flags=re.DOTALL)
    words = [
        re.sub(r"\$\{[^}]*\}", "", x) for pair in strings for x in pair if x
    ]  # ${...} is code, not words
    hits = [x for x in words if BANNED.search(x)] + BANNED.findall(text)
    assert not hits, f"banned wording: {hits}"


def test_every_screen_has_a_nav_link_and_a_title():
    # plain product titles since #415 (Liam, 29 Nov); the question each screen answers is in the About page
    for name in (
        "this-week",
        "dropoff",
        "fisheries",
        "plan",
        "fplan",
        "freports",
        "scene3d",
        "limits",
    ):
        assert f'<a href="#{name}" data-screen="{name}">' in HTML
        assert re.search(
            rf'<section class="screen" data-screen="{name}"[^>]*>\s*<h2 class="screen-title"[^>]*>[^<]+</h2>',
            HTML,
        ), name
    for name in ("ops", "fish"):  # the two services' map overviews
        assert (
            f'<a href="#{name}" data-screen="{name}">' in HTML and f'data-screen="{name}"' in HTML
        )


# "We checked" outcomes (#317): the draft file until contract #329, then the patrol/outcomes stage file (#339)
@pytest.fixture
def draft_only(monkeypatch):
    monkeypatch.setattr(app, "_stage_ready", lambda: False)


def test_outcomes_keep_one_answer_per_site_and_week_and_reject_anything_else(tmp_path, draft_only):
    api = Api(tmp_path / "snapshot.json", tmp_path / "o" / "outcomes.json")
    assert api.get_outcomes() == []
    api.record_outcome("2000_1_2", "2026-W48", "found_nothing")
    res = api.record_outcome("2000_1_2", "2026-W48", "found_something")  # a correction replaces
    rows = res["rows"]
    assert res["stored"] == "draft"
    assert [(r["site_id"], r["iso_week"], r["outcome"]) for r in rows] == [
        ("2000_1_2", "2026-W48", "found_something")
    ]
    assert set(rows[0]) == {"site_id", "iso_week", "outcome", "entered_at"}  # places only, no text
    for bad in (("2000_1_2", "2026-W48", "a boat called X"), ("a b", "2026-W48", "not_visited"),
                ("2000_1_2", "week 48", "not_visited")):  # fmt: skip
        try:
            api.record_outcome(*bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    assert len(api.get_outcomes()) == 1


def test_fallback_server_records_an_outcome(tmp_path, draft_only):
    snap, out = tmp_path / "snapshot.json", tmp_path / "outcomes.json"
    snap.write_text("{}")
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), app._handler(snap, out)) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_port}/outcomes.json"
        body = json.dumps({"site_id": "s1", "iso_week": "2026-W48", "outcome": "not_visited"})
        req = urllib.request.Request(url, body.encode(), {"Content-Type": "application/json"})
        assert json.load(urllib.request.urlopen(req))["rows"][0]["outcome"] == "not_visited"
        assert json.load(urllib.request.urlopen(url))[0]["site_id"] == "s1"
        srv.shutdown()


needs_contract = pytest.mark.skipif(
    "patrol/outcomes" not in SCHEMAS, reason="patrol/outcomes contract (#329) not merged yet"
)


@needs_contract
def test_outcomes_go_to_the_stage_file_and_the_draft_is_merged_once(tmp_path, monkeypatch):
    from core import io

    monkeypatch.setenv("NARCO_DATA", str(tmp_path / "data"))
    draft = tmp_path / "data" / "dashboard" / "outcomes_draft.json"
    draft.parent.mkdir(parents=True)
    draft.write_text(json.dumps([
        {"site_id": "s1", "iso_week": "2026-W47", "outcome": "found_nothing", "entered_at": "2026-11-20T08:00:00Z"},
        {"site_id": "s2", "iso_week": "2026-W47", "outcome": "not_visited", "entered_at": "2026-11-21T08:00:00Z"},
    ]))  # fmt: skip
    api = Api(tmp_path / "snapshot.json", draft)
    assert {r["site_id"] for r in api.get_outcomes()} == {"s1", "s2"} and not draft.exists()
    res = api.record_outcome("s1", "2026-W47", "found_something")  # a correction replaces
    assert res["stored"] == "stage"
    f = io.read_stage("patrol/outcomes")  # checked against the contract on read
    assert len(f) == 2 and str(f["entered_at"].dt.tz) == "UTC"
    assert f.set_index("site_id").loc["s1", "outcome"] == "found_something"
    assert len(api.get_outcomes()) == 2  # the draft is gone, so nothing is merged twice
    try:
        api.record_outcome("s1", "2026-W47", "a boat called X")
        raise AssertionError("free text accepted")
    except ValueError:
        pass


@needs_contract
def test_fallback_server_records_an_outcome_in_the_stage_file(tmp_path, monkeypatch):
    from core import io

    monkeypatch.setenv("NARCO_DATA", str(tmp_path / "data"))
    snap = tmp_path / "snapshot.json"
    snap.write_text("{}")
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), app._handler(snap)) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_port}/outcomes.json"
        body = json.dumps({"site_id": "s1", "iso_week": "2026-W48", "outcome": "found_nothing"})
        req = urllib.request.Request(url, body.encode(), {"Content-Type": "application/json"})
        assert json.load(urllib.request.urlopen(req))["stored"] == "stage"
        srv.shutdown()
    assert io.read_stage("patrol/outcomes")["outcome"].astype(str).tolist() == ["found_nothing"]


# 3D map (#409, #415): map3d.js and the vendored three.js load from the dashboard folder only, and the scene file
# keeps the page's rules: colours from tokens, no statistics, no requests of its own, the fixed vocabulary.
DASH = Path(__file__).parents[1]
SCENE = (DASH / "map3d.js").read_text()
VENDOR = ["three.min.js", "OrbitControls.js", "LICENSE-three.txt"]


def test_only_the_vendored_files_the_page_loads_are_kept():
    # #441: the bloom passes were never loaded
    assert sorted(p.name for p in (DASH / "vendor").iterdir()) == sorted(VENDOR)


def test_scene_files_are_vendored_and_loaded_by_relative_path():
    files = re.search(r"const SCENE_FILES = \[(.*?)\];", HTML, re.DOTALL)
    assert files, "SCENE_FILES not found"
    names = re.findall(r'"([^"]+)"', files.group(1))
    assert names == [
        "vendor/three.min.js",
        "vendor/OrbitControls.js",
        "map3d.js",
    ]  # MapControls lives in OrbitControls.js
    assert (
        all((DASH / n).is_file() for n in names)
        and (DASH / "vendor" / "LICENSE-three.txt").is_file()
    )
    assert '"128"' in (DASH / "vendor" / "three.min.js").read_text()  # three.js r128


def test_scene_file_uses_tokens_no_statistics_and_the_fixed_vocabulary():
    assert not HEX.findall(SCENE) and not re.search(r"\brgba?\(|\bhsla?\(", SCENE)
    assert not COMPUTE.search(SCENE)
    assert not re.search(r"https?://|fetch\(|XMLHttpRequest", SCENE)
    assert not BANNED.search(SCENE)
    tokens, _ = _token_block()
    used = set(re.findall(r'"(--s3-[\w-]+)"', SCENE))
    assert used and all(f"{t}:" in tokens for t in used)
    assert (
        "Possible: " in SCENE and "worth checking" in SCENE
    )  # hypotheses are never shown as findings
    assert (
        "hasWebGL()" in HTML and "s3_no_webgl" in HTML
    )  # without WebGL the rest of the page still works

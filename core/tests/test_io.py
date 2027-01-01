import hashlib
import json
import shutil

import pandas as pd
import pyarrow.parquet as pq
import pytest

from core import io
from core.tests.test_schemas import frame


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("NARCO_DATA", str(tmp_path / "data"))
    cfg = tmp_path / "config.yaml"
    shutil.copy(io.ROOT / "config.yaml", cfg)
    monkeypatch.setattr(io, "CONFIG_PATH", cfg)
    io.write_stage(
        "reference/cells", frame("reference/cells"), "simulated"
    )  # every cell_id must exist here
    return cfg


def test_round_trip_every_parquet_stage():
    for name in io.SCHEMAS:
        io.write_stage(name, frame(name), "simulated")
        back = io.read_stage(name)
        assert (
            len(back) == 1
            and list(back.columns) == list(frame(name).columns)
            or set(back.columns) == set(frame(name).columns)
        )


def test_writing_count_with_zero_exposure_raises():
    bad = frame("aggregate/observed", count=1.0, exposure=0.0)
    with pytest.raises(Exception, match="exposure = 0"):
        io.write_stage("aggregate/observed", bad, "simulated")
    assert not io.stage_path("aggregate/observed").exists()


def test_stamp_has_seed_or_real(sandbox):
    io.write_stage("aggregate/observed", frame("aggregate/observed"), "real")
    import pyarrow.parquet as pq

    meta = pq.read_table(io.stage_path("aggregate/observed")).schema.metadata[b"narco"]
    assert b'"seed": "real"' in meta


def test_only_the_keys_a_stage_reads_make_it_stale(sandbox):
    io.write_stage("aggregate/observed", frame("aggregate/observed"), "simulated")
    io.write_stage("forecast/expected", frame("forecast/expected"), "simulated")
    sandbox.write_text(
        sandbox.read_text().replace("embargo_days: 7", "embargo_days: 14")
    )  # only `split` changes
    io.read_stage("aggregate/observed")  # does not read split: still fresh
    with pytest.raises(ValueError, match="stale"):
        io.read_stage("forecast/expected")


def test_producer_blocks_make_downstream_files_stale(sandbox):  # #426
    io.write_stage("detect/detections", frame("detect/detections"), "real")
    io.write_json_stage("patrol/plan", {"ship": []}, "real")
    text = sandbox.read_text()
    sandbox.write_text(text.replace("  p_fa: 1.0e-7", "  p_fa: 1.0e-6"))
    with pytest.raises(ValueError, match="stale"):
        io.read_stage("detect/detections")
    io.read_json_stage("patrol/plan")  # patrol does not read p4: still fresh
    sandbox.write_text(text.replace("prior_strength: 5", "prior_strength: 6"))
    with pytest.raises(ValueError, match="stale"):
        io.read_json_stage("patrol/plan")


def test_every_stamped_stage_lists_its_reads(sandbox):  # #426: no silent fallback to geometry keys
    from core.config import load
    from core.schemas import JSON_CHECKS

    assert set(io.SCHEMAS) | set(JSON_CHECKS) <= set(load(sandbox)[0]["reads"])


def test_sim_change_stales_simulated_files_only(sandbox):
    io.write_stage("aggregate/observed", frame("aggregate/observed"), "simulated")
    io.write_stage("fuse/cells", frame("fuse/cells"), "real")
    sandbox.write_text(sandbox.read_text().replace("beta0: -4", "beta0: -5"))
    with pytest.raises(ValueError, match="stale"):
        io.read_stage("aggregate/observed")
    io.read_stage("fuse/cells")


def test_unstamped_file_and_bad_names_and_gpkg():
    p = io.stage_path("aggregate/observed")
    p.parent.mkdir(parents=True)
    frame("aggregate/observed").to_parquet(p)
    with pytest.raises(ValueError, match="stamp"):
        io.read_stage("aggregate/observed")
    with pytest.raises(KeyError):
        io.stage_path("nope/nothing")
    assert io.stage_path("aggregate/observed").name == "observed.parquet"
    assert isinstance(pd.read_parquet(p), pd.DataFrame)


def test_date_reads_back_as_timestamps():
    io.write_stage("aggregate/observed", frame("aggregate/observed"), "simulated")
    assert pd.api.types.is_datetime64_dtype(io.read_stage("aggregate/observed")["date"])


def test_raster_paths_sit_under_the_data_root():
    assert (
        io.raster_path("reference/sea_250m")
        == io.stage_path("reference/cells").parent / "sea_250m.tif"
    )
    with pytest.raises(KeyError):
        io.raster_path("reference/nope")


@pytest.mark.parametrize("provenance", ["simulated", "real"])
@pytest.mark.parametrize("name", ["aggregate/observed", "reference/cells"])
def test_read_provenance_round_trips(name, provenance):
    io.write_stage(name, frame(name), provenance)
    assert io.read_provenance(name) == provenance


def test_read_provenance_without_stamp_raises():
    io._sidecar("reference/cells").unlink()
    with pytest.raises(ValueError, match="no config stamp"):
        io.read_provenance("reference/cells")


def test_read_cells_drops_geometry():
    cells = io.read_cells()
    assert "geometry" not in cells.columns and "cell_id" in cells.columns


# #171: stricter types, so format drift fails at write time


def test_dates_must_be_naive_midnight():
    ok = frame("aggregate/observed")
    io.write_stage("aggregate/observed", ok, "simulated")
    for bad in (pd.Timestamp("2026-08-01 12:00"), pd.Timestamp("2026-08-01", tz="UTC")):
        with pytest.raises(Exception, match="calendar dates"):
            io.write_stage("aggregate/observed", ok.assign(date=[bad]), "simulated")


def test_dates_are_stored_as_one_type_whatever_the_writer_passed():
    from datetime import date

    import pyarrow.parquet as pq

    for d in (date(2026, 8, 1), pd.Timestamp("2026-08-01")):
        io.write_stage(
            "aggregate/observed", frame("aggregate/observed").assign(date=[d]), "simulated"
        )
        t = pq.read_schema(io.stage_path("aggregate/observed")).field("date").type
        assert str(t) == "timestamp[ns]"


def test_numeric_ids_are_rejected():
    from pandera.errors import SchemaErrors

    with pytest.raises(SchemaErrors):
        io.write_stage(
            "detect/detections", frame("detect/detections").assign(pass_id=[7]), "simulated"
        )


def test_an_empty_string_dtype_id_column_is_valid():
    """0 rows with pandas' string dtype (what match writes when there are no events) pass the id check."""
    empty = frame("detect/detections").iloc[0:0].astype({"pass_id": "string"})
    io.write_stage("detect/detections", empty, "simulated")
    assert io.read_stage("detect/detections").empty


def test_an_empty_sites_file_keeps_its_list_types():
    """A 0-row fuse/sites gets the same Arrow types as a non-empty one, not `null`."""
    import pyarrow.parquet as pq

    full = frame("fuse/sites")
    io.write_stage("fuse/sites", full, "simulated")
    want = pq.read_schema(io.stage_path("fuse/sites"))
    io.write_stage("fuse/sites", full.iloc[0:0], "simulated")
    got = pq.read_schema(io.stage_path("fuse/sites"))
    for col in ("reasons", "top_piers", "site_id"):
        assert got.field(col).type == want.field(col).type
    assert io.read_stage("fuse/sites").empty


def test_nullable_flags_and_number_lists_round_trip_through_parquet():  # #320, #346
    f = pd.concat(
        [
            frame("fuse/fisheries", cell_id=c, in_closed_area=v)
            for c, v in (("2000_0_0", True), ("2000_0_0", None))
        ],
        ignore_index=True,
    ).assign(week=[pd.Timestamp("2026-11-23").date(), pd.Timestamp("2026-11-30").date()])
    io.write_stage("fuse/fisheries", f, "simulated")
    back = io.read_stage("fuse/fisheries")
    assert back["in_closed_area"].dtype == "boolean"
    assert back["in_closed_area"][0] and pd.isna(back["in_closed_area"][1])
    assert [list(v) for v in back["top_harbours_hours"]] == [[0.5, 1.0]] * 2
    sites = frame("fuse/sites", check_outside_fishing=None, top_piers_hours=[0.3])
    io.write_stage("fuse/sites", sites, "simulated")
    assert pd.isna(io.read_stage("fuse/sites")["check_outside_fishing"][0])


def test_empty_number_lists_keep_their_type():
    empty = frame("fuse/fisheries").iloc[:0]
    io.write_stage("fuse/fisheries", empty, "simulated")
    import pyarrow.parquet as pq

    t = pq.read_schema(io.stage_path("fuse/fisheries")).field("top_harbours_hours").type
    assert str(t) == "list<element: double>" and io.read_stage("fuse/fisheries").empty


def test_closed_areas_layer_round_trips_with_and_without_dates():  # #322
    import geopandas as gpd

    areas = pd.concat(
        [
            frame("reference/closed_areas"),
            frame(
                "reference/closed_areas",
                area_id="a2",
                type="protected_area",
                start_date=pd.NaT,
                end_date=pd.NaT,
            ),
        ],
        ignore_index=True,
    )
    io.write_stage("reference/closed_areas", gpd.GeoDataFrame(areas, crs=32629), "simulated")
    back = io.read_stage("reference/closed_areas")
    assert list(back["type"]) == ["closure", "protected_area"] and back[
        "end_date"
    ].isna().tolist() == [False, True]
    assert io.read_stage("reference/cells")["cell_id"].tolist() == [
        "2000_0_0"
    ]  # the other layers are untouched


def test_raw_is_real_only_without_simulated_or_stub_files(tmp_path, monkeypatch):
    monkeypatch.setenv("NARCO_RAW", str(tmp_path))
    assert not io.raw_is_real()  # no manifest
    f = {"request": {"bbox": [0, 0, 1, 1]}, "sha256": "x"}
    for marker, real in ((None, True), ("simulated", False), ("stub", False)):
        req = dict(f["request"], **({marker: True} if marker else {}))
        (tmp_path / "manifest.json").write_text(
            json.dumps({"files": {"a.tif": {**f, "request": req}}})
        )
        assert io.raw_is_real() is real


def test_data_root_follows_narco_data(tmp_path):
    assert io.data_root() == tmp_path / "data"  # the sandbox fixture sets NARCO_DATA
    assert io.stage_path("aggregate/observed") == tmp_path / "data/aggregate/observed.parquet"


def test_has_stage_means_written_and_still_lets_read_stage_refuse_a_stale_file(sandbox):
    # #442: export asks this instead of catching read_stage's ValueError, which also meant "stale"
    assert io.has_stage("reference/cells") and not io.has_stage("aggregate/observed")
    assert not io.has_stage("reference/land")  # layers.gpkg exists, but this layer has no stamp
    io.write_stage("aggregate/observed", frame("aggregate/observed"), "simulated")
    assert io.has_stage("aggregate/observed")
    sandbox.write_text(
        sandbox.read_text().replace("ship_history_days: 730", "ship_history_days: 731")
    )
    assert io.has_stage("aggregate/observed")
    with pytest.raises(ValueError, match="stale"):
        io.read_stage("aggregate/observed")


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """raw/ with both GFW files, and the manifest as ingest.cache writes it."""
    root = tmp_path / "raw"
    root.mkdir()
    monkeypatch.setenv("NARCO_RAW", str(root))
    for name in ("gfw_sar.parquet", "gfw_presence.parquet"):
        _download(root, name, f"first {name}")
    return root


def _download(root, name, text):
    """Write raw/<name> and its manifest entry; the manifest time is an hour ahead, so the file counts as unchanged."""
    path, manifest = root / name, root / "manifest.json"
    path.write_text(text)
    files = json.loads(manifest.read_text())["files"] if manifest.exists() else {}
    when = (pd.Timestamp.now("UTC") + pd.Timedelta("1h")).strftime("%Y-%m-%dT%H:%M:%SZ")
    files[name] = {"request": {}, "sha256": _sha(text), "download_time": when}
    manifest.write_text(json.dumps({"files": files}))


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _write(*names):
    for name in names:
        io.write_stage(name, frame(name), "real")


_LOOKS_FROM = ("reference/cells", "reference/presence_2km", "reference/gfw_spots")


def test_a_changed_download_makes_every_stage_built_from_it_out_of_date(raw):  # #599
    (raw / "land-10m.json").write_text("land")
    _write(*_LOOKS_FROM, "engine/looks", "engine/maps")
    stamp = json.loads(
        pq.read_schema(io.stage_path("engine/maps")).metadata[b"narco"]
    )  # inherited through engine/looks, which alone reads raw/gfw_sar.parquet
    assert stamp["raw"] == {
        "gfw_sar.parquet": _sha("first gfw_sar.parquet"),
        "gfw_presence.parquet": _sha("first gfw_presence.parquet"),
        "land-10m.json": _sha("land"),  # not in the manifest: hashed
    }
    io.read_stage("engine/maps")
    _download(raw, "gfw_sar.parquet", "second")
    io.read_stage("reference/presence_2km")  # made from another file: still fresh
    for name in ("engine/looks", "engine/maps"):
        with pytest.raises(ValueError, match=r"out of date: raw/gfw_sar\.parquet changed"):
            io.read_stage(name)
    _write("engine/looks", "engine/maps")
    io.read_stage("engine/maps")


def test_a_raw_file_changed_behind_the_manifests_back_is_noticed(raw):  # #599
    _write("reference/presence_2km")
    manifest = json.loads((raw / "manifest.json").read_text())
    manifest["files"]["gfw_presence.parquet"]["download_time"] = "2026-11-29T00:00:00Z"
    (raw / "manifest.json").write_text(json.dumps(manifest))
    io.read_stage("reference/presence_2km")  # a copy has a new time but the same bytes
    (raw / "gfw_presence.parquet").write_text("edited by hand")
    with pytest.raises(ValueError, match="out of date"):
        io.read_stage("reference/presence_2km")


def test_a_new_scene_in_a_raw_folder_counts_as_a_change(raw):  # #599
    (raw / "s1").mkdir()
    _download(raw, "s1/a.json", "a")
    _write("coverage/exposure")
    io.read_stage("coverage/exposure")
    _download(raw, "s1/b.json", "b")
    with pytest.raises(ValueError, match="raw/s1"):
        io.read_stage("coverage/exposure")


def test_json_stages_notice_changed_downloads_but_learnt_state_outlives_them(raw):  # #599
    _write("reference/cells")
    io.write_json_stage("patrol/plan", {"ship": []}, "real")
    io.write_json_stage("patrol/bandit_state", {}, "real")
    _download(raw, "gfw_presence.parquet", "second")
    with pytest.raises(ValueError, match="out of date"):
        io.read_json_stage("patrol/plan")
    io.read_json_stage("patrol/bandit_state")


def test_files_that_cannot_be_checked_are_read_with_a_warning(raw, caplog):  # #599
    (raw / "land-10m.json").write_text("land")
    _write(*_LOOKS_FROM, "engine/looks")
    io.read_stage("engine/looks")
    assert not caplog.records
    # a file from before #599: the same stamp without `raw`
    path = io.stage_path("reference/presence_2km")
    table = pq.read_table(path)
    stamp = json.loads(table.schema.metadata[b"narco"])
    del stamp["raw"]
    pq.write_table(table.replace_schema_metadata({b"narco": json.dumps(stamp).encode()}), path)
    assert len(io.read_stage("reference/presence_2km")) == 1
    assert "cannot tell whether reference/presence_2km is out of date" in caplog.text
    _write("engine/looks")  # fresh, but one of its inputs is unknown
    caplog.clear()
    io.read_stage("engine/looks")
    assert "reference/presence_2km" in caplog.text
    # raw/ gone: nothing to compare with
    _write("reference/presence_2km")
    shutil.rmtree(raw)
    caplog.clear()
    assert len(io.read_stage("reference/presence_2km")) == 1
    assert "gfw_presence.parquet" in caplog.text


def test_simulated_stages_claim_no_download(raw, caplog):  # #599: seed and config name their data
    name = "reference/presence_2km"
    io.write_stage(name, frame(name), "simulated")
    assert b'"raw"' not in pq.read_schema(io.stage_path(name)).metadata[b"narco"]
    _download(raw, "gfw_presence.parquet", "second")
    io.read_stage("reference/presence_2km")
    assert not caplog.records


def test_every_stage_says_what_it_is_made_from(sandbox):  # #599
    from core.config import load
    from core.schemas import JSON_CHECKS

    made_from = load(sandbox)[0]["made_from"]
    stages = set(io.SCHEMAS) | set(JSON_CHECKS)
    assert set(made_from) == stages
    folders = {s.split("/")[0] for s in stages}
    for name, inputs in made_from.items():
        for i in inputs or ():  # a mistyped stage name would pass for a raw file that is not there
            assert i in io.SCHEMAS or i.split("/")[0] not in folders, (name, i)

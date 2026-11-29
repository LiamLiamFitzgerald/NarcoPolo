"""Round trip for scripts/data_share.py: no network, gh not called."""

import json
import os
from pathlib import Path

import pytest

from scripts import data_share as ds


def _raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    (raw / "s1").mkdir(parents=True)
    (raw / "s1" / "scene.tif").write_bytes(
        os.urandom(1_000_000)
    )  # incompressible: several parts below
    (raw / "manifest.json").write_text('{"files": []}')
    (raw / ".env").write_text("TOKEN=x")
    (raw / "gfw_token.txt").write_text("x")
    return raw


def test_pack_unpack_round_trip_drops_secrets(tmp_path: Path) -> None:
    raw, out, back = _raw(tmp_path), tmp_path / "out", tmp_path / "back"
    out.mkdir()
    assets = ds.pack(raw, out, part_bytes=200_000)
    assert len(assets) > 2 and assets[-1].name == "parts.json"
    assert ds.unpack(out, back) == 2
    assert (back / "s1" / "scene.tif").read_bytes() == (raw / "s1" / "scene.tif").read_bytes()
    assert not (back / ".env").exists() and not (back / "gfw_token.txt").exists()


def test_unpack_refuses_a_corrupted_part(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    ds.pack(_raw(tmp_path), out, part_bytes=200_000)
    name = json.loads((out / "parts.json").read_text())["parts"][0][0]
    (out / name).write_bytes(b"broken")
    with pytest.raises(SystemExit, match="checksum"):
        ds.unpack(out, tmp_path / "back")

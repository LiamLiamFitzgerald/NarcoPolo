"""Share real downloads (raw/) between agents and laptops through a GitHub Release.

    uv run python -m scripts.data_share push   # zip raw/, upload to release `data-latest`
    uv run python -m scripts.data_share pull   # download, check, unpack into raw/

raw/ never goes into git (too big, and GitHub refuses files over 100 MB). A release keeps it out
of history, takes files up to 2 GB, and every agent with `gh` can fetch it. Big archives are cut
into parts and joined back on pull; every part carries a SHA-256 in parts.json.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from core import io

REPO = "LiamLiamFitzgerald/NarcoPolo"
TAG = "data-latest"
PART_BYTES = 1_900_000_000  # under GitHub's 2 GB per release asset
NAME = "narco_raw.zip"
# never shared, whatever folder they sit in
SECRET = ["*.env", ".env*", "*token*", "*secret*", "*.netrc", "*credential*", "*.pem", "*.key"]


def _secret(p: Path) -> bool:
    return any(fnmatch.fnmatch(p.name.lower(), pat) for pat in SECRET)


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pack(raw: Path, out: Path, part_bytes: int = PART_BYTES) -> list[Path]:
    """Zip raw/ (secrets left out) into out/, cut into parts, write parts.json."""
    files = [p for p in sorted(raw.rglob("*")) if p.is_file() and not _secret(p)]
    if not files:
        raise SystemExit(f"nothing to share in {raw}")
    whole = out / NAME
    with zipfile.ZipFile(whole, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.relative_to(raw).as_posix())
    parts: list[Path] = []
    with whole.open("rb") as f:
        for i, chunk in enumerate(iter(lambda: f.read(part_bytes), b"")):
            part = out / f"{NAME}.{i:03d}"
            part.write_bytes(chunk)
            parts.append(part)
    meta = {
        "zip_sha256": _sha(whole),
        "files": len(files),
        "parts": [[p.name, _sha(p)] for p in parts],
    }
    whole.unlink()
    (out / "parts.json").write_text(json.dumps(meta, indent=1))
    return [*parts, out / "parts.json"]


def unpack(src: Path, raw: Path) -> int:
    """Check every part against parts.json, join them, unzip into raw/. Returns files written."""
    meta = json.loads((src / "parts.json").read_text())
    whole = src / NAME
    with whole.open("wb") as w:
        for name, sha in meta["parts"]:
            part = src / name
            if _sha(part) != sha:
                raise SystemExit(f"{name}: checksum mismatch, download it again")
            with part.open("rb") as r:
                shutil.copyfileobj(r, w)
    if _sha(whole) != meta["zip_sha256"]:
        raise SystemExit("joined archive does not match parts.json")
    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(whole) as z:
        for n in z.namelist():  # refuse paths that climb out of raw/
            if Path(n).is_absolute() or ".." in Path(n).parts:
                raise SystemExit(f"unsafe path in archive: {n}")
        z.extractall(raw)
    return meta["files"]


def _gh(*args: str) -> subprocess.CompletedProcess[str]:
    if not shutil.which("gh"):
        raise SystemExit("needs the GitHub CLI `gh`, signed in (gh auth login)")
    return subprocess.run(["gh", *args], text=True, capture_output=True, check=False)


def push(tag: str) -> None:
    with tempfile.TemporaryDirectory() as t:
        assets = pack(io.raw_root(), Path(t))
        if _gh("release", "view", tag, "--repo", REPO).returncode != 0:
            r = _gh(
                "release",
                "create",
                tag,
                "--repo",
                REPO,
                "--prerelease",
                "--title",
                "Shared raw data",
                "--notes",
                "raw/ snapshot for the pipeline (scripts/data_share.py). Not for git history.",
            )
            if r.returncode != 0:
                raise SystemExit(r.stderr)
        old = _gh(
            "release", "view", tag, "--repo", REPO, "--json", "assets", "-q", ".assets[].name"
        )
        for name in old.stdout.split():  # drop parts left from a bigger earlier push
            if name.startswith(NAME) and name not in {a.name for a in assets}:
                _gh("release", "delete-asset", tag, name, "--repo", REPO, "--yes")
        r = _gh("release", "upload", tag, *map(str, assets), "--repo", REPO, "--clobber")
        if r.returncode != 0:
            raise SystemExit(r.stderr)
        size = sum(a.stat().st_size for a in assets) / 1e6
        print(f"pushed {len(assets) - 1} part(s), {size:.0f} MB, to release {tag}")


def pull(tag: str) -> None:
    # REST only: `gh release download` uses GraphQL, which Claude Code sessions can't reach
    with tempfile.TemporaryDirectory() as t:
        r = _gh(
            "api", f"repos/{REPO}/releases/tags/{tag}", "--jq", '.assets[] | "\\(.id) \\(.name)"'
        )
        if r.returncode != 0:
            raise SystemExit(r.stderr or f"no release {tag}")
        for line in r.stdout.split("\n"):
            if not line.strip():
                continue
            aid, name = line.split(" ", 1)
            if not (name.startswith(NAME) or name == "parts.json"):
                continue
            with open(Path(t) / name, "wb") as f:
                d = subprocess.run(
                    [
                        "gh",
                        "api",
                        "-H",
                        "Accept: application/octet-stream",
                        f"repos/{REPO}/releases/assets/{aid}",
                    ],
                    stdout=f,
                    check=False,
                )
            if d.returncode != 0:
                raise SystemExit(f"download of {name} failed")
        n = unpack(Path(t), io.raw_root())
        print(f"unpacked {n} files into {io.raw_root()}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("action", choices=["push", "pull"])
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    (push if a.action == "push" else pull)(a.tag)


if __name__ == "__main__":
    main()

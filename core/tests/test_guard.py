"""The guard hook (.claude/hooks/guard.py): any branch may edit any folder (#450), main and integration
are never edited, scratchpad writes are allowed (#106), and the commit hook tags area branches."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.narco_module import current_module, module_from_branch

ROOT = Path(__file__).resolve().parents[2]
HOOK = str(ROOT / ".claude" / "hooks" / "guard.py")


def _repo(tmp_path: Path, branch: str) -> Path:
    """A throwaway repo on `branch`, so tests don't depend on the branch the test run is on."""
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", branch, str(repo)], check=True)
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(
        ["git", "-C", str(repo), *ident, "commit", "-q", "--allow-empty", "-m", "init"], check=True
    )
    return repo


def _run(repo: Path, tool: str, tool_input: dict, **env: str) -> subprocess.CompletedProcess:
    e = {**os.environ, "CLAUDE_PROJECT_DIR": str(repo), **env}
    payload = json.dumps({"tool_name": tool, "tool_input": tool_input})
    return subprocess.run(
        [sys.executable, HOOK], check=False, input=payload, text=True, env=e, capture_output=True
    )


def _write(repo: Path, path: str, **env: str) -> subprocess.CompletedProcess:
    return _run(repo, "Write", {"file_path": path}, **env)


@pytest.mark.parametrize("branch", ["mod/p4/1", "task/433", "refactor/stats"])
def test_any_branch_may_edit_any_folder(tmp_path, branch):
    repo = _repo(tmp_path, branch)
    for folder in ("core", "detect", "fuse", "dashboard", ".github"):
        assert _write(repo, str(repo / folder / "x.py")).returncode == 0


@pytest.mark.parametrize("branch", ["main", "integration"])
def test_main_and_integration_are_never_edited(tmp_path, branch):
    repo = _repo(tmp_path, branch)
    r = _write(repo, str(repo / "core" / "io.py"))
    assert r.returncode == 2 and "never edit on main or integration" in r.stderr


def test_session_scratchpad_is_writable_on_any_branch(tmp_path):
    repo = _repo(tmp_path, "main")
    assert _write(repo, "/tmp/claude-0/-home-user-NarcoPolo/abc/scratchpad/x.py").returncode == 0
    assert _write(repo, "/tmp/claude-0/x/abc/scratchpad/sub/x.png").returncode == 0


def test_narco_scratch_is_writable(tmp_path):
    repo = _repo(tmp_path, "main")
    scratch = tmp_path / "s"
    assert _write(repo, str(scratch / "a.txt"), NARCO_SCRATCH=str(scratch)).returncode == 0


def test_other_paths_outside_the_repo_stay_blocked(tmp_path):
    repo = _repo(tmp_path, "task/1")
    assert _write(repo, "/tmp/elsewhere/x.py").returncode == 2
    assert _write(repo, "/tmp/claude-0/proj/abc/notes/x.py").returncode == 2  # not a scratchpad
    assert _write(repo, "/tmp/claude-0/scratchpad").returncode == 2  # the folder, not a file in it


@pytest.mark.parametrize(
    ("cmd", "blocked"),
    [
        ("git push -u origin task/1", False),
        ("git push origin integration", True),
        ("git push origin HEAD:main", True),
        ("git push --force origin task/1", True),
        ("cat .env", True),
        ("cat .env.example", False),
        ("curl -s https://example.org", False),  # network limits were per module; gone (#450)
    ],
)
def test_shell_rules(tmp_path, cmd, blocked):
    repo = _repo(tmp_path, "task/1")
    assert (_run(repo, "Bash", {"command": cmd}).returncode == 2) == blocked


def test_secrets_files_are_never_read(tmp_path):
    repo = _repo(tmp_path, "task/1")
    assert _run(repo, "Read", {"file_path": str(repo / ".env")}).returncode == 2
    assert _run(repo, "Read", {"file_path": str(repo / ".env.example")}).returncode == 0


def test_a_broken_guard_fails_closed(tmp_path):
    repo = _repo(tmp_path, "task/1")
    e = {**os.environ, "CLAUDE_PROJECT_DIR": str(repo)}
    r = subprocess.run(
        [sys.executable, HOOK], input="not json", text=True, env=e, capture_output=True, check=False
    )
    assert r.returncode == 2 and "guard error" in r.stderr


@pytest.mark.parametrize(
    ("branch", "module"),
    [
        ("mod/p4/12", "P4"),
        pytest.param(
            "MOD/P7/x",
            "P7",
            marks=pytest.mark.xfail(
                strict=True,
                reason=".githooks/commit-msg matches 'mod/' case-sensitively; CI ignores case (#182)",
            ),
        ),
        ("mod/p8/1", None),
        ("main", None),
        ("task/433", None),
        ("feature/mod/p1/1", None),
    ],
)
def test_commit_hook_tags_area_branches(tmp_path, branch, module):
    repo = _repo(tmp_path, branch)
    assert module_from_branch(branch) == current_module(repo) == module
    hook = ROOT / ".githooks" / "commit-msg"
    shutil.copytree(ROOT / "scripts", repo / "scripts")
    msg = tmp_path / "msg"
    msg.write_text("add a thing\n")
    subprocess.run(["bash", str(hook), str(msg)], cwd=repo, check=True)
    first = msg.read_text().splitlines()[0]
    assert first == (f"[{module}] add a thing" if module else "add a thing")

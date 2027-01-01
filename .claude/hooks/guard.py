#!/usr/bin/env python3
"""Claude Code PreToolUse guard.

Blocks (exit code 2, reason on stderr, which Claude sees):
- repo edits on main or integration (work on a branch and open a PR)
- edits outside the repository, except scratch files
- pushes to main or integration, and force pushes
- reading secrets files

Module ownership (P1..P7 folders) was removed on 4 Dec 2026 (#450): any branch may edit any folder.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
PROTECTED = {"main", "integration"}


def branch() -> str:
    r = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return r.stdout.strip() if r.returncode == 0 else ""


def scratch(path_str: str) -> bool:
    """A throwaway file outside the repo: under $NARCO_SCRATCH, or a Claude Code session scratchpad
    (/tmp/claude-<uid>/.../scratchpad/...). It cannot touch the repo, so it is always allowed (#106)."""
    p = Path(path_str).resolve()
    roots = [Path(os.environ["NARCO_SCRATCH"]).resolve()] if os.environ.get("NARCO_SCRATCH") else []
    if any(p == r or r in p.parents for r in roots):
        return True
    parts = p.parts
    return (
        len(parts) > 3
        and parts[1] == "tmp"
        and parts[2].startswith("claude-")
        and "scratchpad" in parts[3:-1]
    )


def block(reason: str) -> None:
    print(f"Blocked by NarcoPolo guard: {reason}", file=sys.stderr)
    sys.exit(2)


def rel(path_str: str) -> str | None:
    p = Path(path_str)
    if not p.is_absolute():
        p = Path.cwd() / p
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return None


def main() -> None:
    data = json.load(sys.stdin)
    tool = data.get("tool_name", "")
    inp = data.get("tool_input", {}) or {}

    if tool in EDIT_TOOLS:
        target = inp.get("file_path") or inp.get("notebook_path") or ""
        if rel(target) is None:
            if scratch(target):
                return
            block(f"{target} is outside the repository.")
        if branch() in PROTECTED:
            block(
                "never edit on main or integration: start a branch (scripts/new_task.sh <issue>) and open a PR."
            )

    elif tool == "Read":
        name = Path(inp.get("file_path", "")).name
        if name == ".env" or name.startswith(".env.") and name != ".env.example":
            block("secrets files are never read by agents.")

    elif tool == "Bash":
        cmd = inp.get("command", "")
        if re.search(r"git\s+push\b.*(--force|\s-f\b)", cmd):
            block("force pushes are not allowed.")
        if re.search(r"git\s+push\b[^;&|]*?(?:^|\s|:)(main|integration)(?=\s|$)", cmd):
            block("push your own branch and open a PR; never push to main or integration.")
        env_tokens = re.findall(r"(?<![\w./-])(\.env(?:\.[\w.-]+)?)(?![\w.-])", cmd)
        if any(t != ".env.example" for t in env_tokens):
            block("secrets files are never read by agents.")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001  fail closed: a broken guard must not let edits through (#182)
        block(f"guard error ({type(e).__name__}: {e}).")

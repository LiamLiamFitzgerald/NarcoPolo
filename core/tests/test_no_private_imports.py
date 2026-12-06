"""No package imports another package's private names (#431): `from x import _y` across top-level packages fails.
Same scope as tach.toml: pipeline code only, not tests or scripts. Share a helper by making it public in core."""

import ast

from core import io

# (importing file, module, name) still waiting on another issue; delete the entry when it lands.
ALLOWED = {("validate/train.py", "fuse.features", "_midp")}  # #424 moves mid-p into core.stats


def _private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _cross_package_private_imports() -> set[tuple[str, str, str]]:
    found = set()
    for pkg in sorted(p for p in io.ROOT.iterdir() if (p / "__init__.py").exists()):
        for path in pkg.rglob("*.py"):
            rel = path.relative_to(io.ROOT)
            if "tests" in rel.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                    continue
                if node.module.split(".")[0] == pkg.name:
                    continue
                for alias in node.names:
                    if _private(alias.name) or any(map(_private, node.module.split("."))):
                        found.add((rel.as_posix(), node.module, alias.name))
    return found


def test_no_package_imports_another_packages_private_names():
    assert _cross_package_private_imports() - ALLOWED == set()


def test_the_scan_finds_a_private_import(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "__init__.py").write_text("from b.c import _hidden\nfrom a.x import _own\n")
    (tmp_path / "a" / "tests").mkdir()
    (tmp_path / "a" / "tests" / "t.py").write_text("from b import _ok_in_tests\n")
    monkeypatch.setattr(io, "ROOT", tmp_path)
    assert _cross_package_private_imports() == {("a/__init__.py", "b.c", "_hidden")}

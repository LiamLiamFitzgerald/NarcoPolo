"""#425: every key code reads through core.config.section must exist in config.yaml (no code-side defaults)."""

import ast
from collections.abc import Iterable, Mapping
from pathlib import Path

from core import io
from core.config import load

_SKIP = {".venv", ".git", ".wt", "graphify-out"}


def _files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*.py") if not _SKIP & set(p.relative_to(root).parts)]


def _section_block(node: ast.AST) -> str | None:
    """The block name of a `section(cfg, "name")` call, else None."""
    if isinstance(node, ast.Call) and len(node.args) == 2:
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        arg = node.args[1]
        if name == "section" and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value
    return None


def _module(root: Path, p: Path) -> str:
    return ".".join(p.relative_to(root).with_suffix("").parts).removesuffix(".__init__")


def unknown_reads(root: Path, files: Iterable[Path], cfg: Mapping) -> tuple[list[str], int]:
    """(`file:line block.key` for each read of a key config.yaml lacks, number of reads checked)."""
    trees = {p: ast.parse(p.read_text(), str(p)) for p in files}
    # (module, name) -> block, for `NAME = section(cfg, "block")`
    exported: dict[tuple[str, str], str] = {}
    for p, tree in trees.items():
        for n in tree.body:
            if isinstance(n, ast.Assign) and (b := _section_block(n.value)):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        exported[_module(root, p), t.id] = b
    bad, n_reads = [], 0
    for p, tree in trees.items():
        local = {k[1]: b for k, b in exported.items() if k[0] == _module(root, p)}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module:
                for a in n.names:
                    if (b := exported.get((n.module, a.name))) is not None:
                        local[a.asname or a.name] = b
        for n in ast.walk(tree):
            if b := _section_block(n):
                n_reads += 1
                if b not in cfg:
                    bad.append(f"{p}:{getattr(n, 'lineno', '?')} {b}")
            key_of = None
            if isinstance(n, ast.Subscript):
                key_of = (n.value, n.slice)
            elif (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "get"
                and n.args
            ):
                key_of = (n.func.value, n.args[0])
            if key_of is None or not (
                isinstance(key_of[1], ast.Constant) and isinstance(key_of[1].value, str)
            ):
                continue
            v = key_of[0]
            b = local.get(v.id) if isinstance(v, ast.Name) else _section_block(v)
            if b is None:
                continue
            n_reads += 1
            if b not in cfg or key_of[1].value not in cfg[b]:
                bad.append(f"{p}:{getattr(n, 'lineno', '?')} {b}.{key_of[1].value}")
    return bad, n_reads


def test_every_section_key_read_is_in_config_yaml():
    bad, n = unknown_reads(io.ROOT, _files(io.ROOT), load(io.CONFIG_PATH)[0])
    assert n > 100, f"only {n} section reads found: the scan has stopped seeing the code"
    assert not bad, "keys read but not in config.yaml:\n" + "\n".join(bad)


def test_the_scan_catches_a_missing_key(tmp_path):
    (tmp_path / "a.py").write_text(
        'from core.config import section\nP = section(cfg, "p4")\nx = P["pixel_m"]\n'
    )
    (tmp_path / "b.py").write_text(
        'from a import P as Q\ny = Q["nope"] + Q.get("pixel_m")\nz = section(c, "p9")\n'
    )
    bad, n = unknown_reads(tmp_path, _files(tmp_path), {"p4": {"pixel_m": 10}})
    assert n == 5 and sorted(b.split(" ")[1] for b in bad) == ["p4.nope", "p9"]

"""Check that test patches reach a module that defines or reads the patched name."""

from __future__ import annotations

import ast
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from tests.support.source_files import python_sources

TESTS = Path(__file__).resolve().parents[2]


def _module_aliases(tree: ast.AST) -> dict[str, str]:
    modules = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for imported in node.names:
                if imported.name.startswith("cloudet"):
                    modules[imported.asname or imported.name] = imported.name
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("cloudet"):
            for imported in node.names:
                full_name = f"{node.module}.{imported.name}"
                try:
                    if find_spec(full_name) is not None:
                        modules[imported.asname or imported.name] = full_name
                except (ImportError, ValueError):
                    pass
    return modules


def _patch_targets(node: ast.AST):
    """Yield module expressions and names set by either patch syntax."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setattr" and len(node.args) >= 2):
        target, name = node.args[:2]
        if isinstance(name, ast.Constant) and isinstance(name.value, str):
            yield target, name.value
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, ast.Attribute):
                yield target.value, target.attr


@lru_cache(maxsize=None)
def _reaches(module_name: str) -> set[str]:
    """The names a patch on the module acts on: those it defines at its top level and those its own
    code loads (in its functions or at its top level); not the ones it only imports and passes on."""
    path = find_spec(module_name).origin
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if isinstance(t, ast.Name):
                    names.add(t.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            names.add(node.id)
    return names


def test_patches_reach_runtime_readers():
    """Every patch reaches code that reads the name."""
    missed = []
    sources = python_sources(TESTS)
    assert any(source.parent != TESTS for source in sources)
    for source in sources:
        tree = ast.parse(source.read_text(encoding="utf-8"))
        modules = _module_aliases(tree)
        for node in ast.walk(tree):
            for target, name in _patch_targets(node):
                module = modules.get(ast.unparse(target))
                if module is not None and name not in _reaches(module):
                    missed.append(f"{source.relative_to(TESTS)}:{node.lineno}: {module} neither defines nor reads {name}")
    assert not missed, "patches that reach nothing:\n" + "\n".join(missed)

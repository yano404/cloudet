"""Every ``monkeypatch.setattr(<cloudet module>, "<name>", …)`` in the tests lands where it can act: the
module defines the name (callers that import it at call time get the patch) or its own code reads it. A
patch on a module that only re-exports the name (``registration.run`` after its split) reaches nothing,
and the test that relies on it passes without testing anything."""

from __future__ import annotations

import ast
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from tests.support.source_files import python_sources

TESTS = Path(__file__).resolve().parents[2]


def _module_aliases(tree: ast.AST) -> dict[str, str]:
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("cloudet") and a.asname:
                    out[a.asname] = a.name
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("cloudet"):
            for a in node.names:
                full = f"{node.module}.{a.name}"
                try:
                    if find_spec(full) is not None:
                        out[a.asname or a.name] = full
                except (ImportError, ValueError):
                    pass
    return out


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
        alias = _module_aliases(tree)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "setattr" and len(node.args) >= 2):
                continue
            target, name = node.args[0], node.args[1]
            if not (isinstance(target, ast.Name) and target.id in alias and isinstance(name, ast.Constant)
                    and isinstance(name.value, str)):
                continue
            mod = alias[target.id]
            if name.value not in _reaches(mod):
                missed.append(f"{source.relative_to(TESTS)}:{node.lineno}: {mod} neither defines nor reads {name.value}")
    assert not missed, "patches that reach nothing:\n" + "\n".join(missed)

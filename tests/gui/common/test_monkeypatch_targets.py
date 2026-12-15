"""Check that test patches reach a module that defines or reads the patched name."""

from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path

from tests.support.source_files import python_sources

TESTS = Path(__file__).resolve().parents[2]
PACKAGE = TESTS.parent / "cloudet"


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
                if _module_path(full_name) is not None:
                    modules[imported.asname or imported.name] = full_name
    return modules


def _patch_targets(node: ast.AST):
    """Yield module references and the names set on them."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setattr" and len(node.args) >= 2):
        target, name = node.args[:2]
        if isinstance(target, ast.Constant) and isinstance(target.value, str):
            module, _, member = target.value.rpartition(".")
            yield module, member
        elif isinstance(name, ast.Constant) and isinstance(name.value, str):
            yield ast.unparse(target), name.value
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, ast.Attribute):
                yield ast.unparse(target.value), target.attr


@lru_cache(maxsize=None)
def _module_path(name: str) -> Path | None:
    parts = name.split(".")
    if parts[0] != PACKAGE.name or any(not part.isidentifier() for part in parts):
        return None
    path = PACKAGE.joinpath(*parts[1:])
    package_file = path / "__init__.py"
    if package_file.is_file():
        return package_file
    module_file = path.with_suffix(".py")
    return module_file if module_file.is_file() else None


def _patch_module(reference: str, aliases: dict[str, str]) -> str | None:
    """Resolve a patch reference when it points directly to a Cloudet module."""
    root, separator, path_in_package = reference.partition(".")
    if root in aliases:
        reference = aliases[root] + separator + path_in_package
    if reference == "cloudet" or reference.startswith("cloudet."):
        return reference if _module_path(reference) is not None else None
    return None


@lru_cache(maxsize=None)
def _reaches(module_name: str) -> set[str]:
    """The names a patch on the module acts on: those it defines at its top level and those its own
    code loads (in its functions or at its top level); not the ones it only imports and passes on."""
    path = _module_path(module_name)
    tree = ast.parse(path.read_text(encoding="utf-8"))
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
            for reference, name in _patch_targets(node):
                module = _patch_module(reference, modules)
                if module is not None and name not in _reaches(module):
                    missed.append(f"{source.relative_to(TESTS)}:{node.lineno}: {module} neither defines nor reads {name}")
    assert not missed, "patches that reach nothing:\n" + "\n".join(missed)

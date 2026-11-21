"""Structure of the window's mixins: shared state is declared once, nothing is probed.

The mixins share one ``self``. These checks keep that sharing explicit:

- no ``hasattr(self, "x")`` / ``getattr(self, "x", ...)``: a misspelt or renamed
  name would silently read as "absent" and switch a feature off;
- an attribute that one mixin writes and another reads is declared on
  :class:`~cloudet.ui.window_state.WindowState` (so it exists from the start
  and its owner is documented);
- every attribute has one writer: only one module assigns it; the others
  change it through that module's methods;
- the open cloud is replaced only through ``WindowState._set_cloud`` /
  ``_attach_to_cloud``.
"""

from __future__ import annotations

import ast
import collections
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from cloudet.ui.window_state import WindowState  # noqa: E402

UI = Path(__file__).resolve().parents[1] / "cloudet" / "ui"
COMPOSITION_ROOT = {"main_window.py", "window_state.py"}


def _modules():
    for path in sorted(UI.glob("*.py")):
        yield path, ast.parse(path.read_text(encoding="utf-8"))


def _self_attrs(tree):
    """(attribute, is_store) for every ``self.<attr>`` in the window's classes (not workers)."""
    for cls in tree.body:
        if not (isinstance(cls, ast.ClassDef) and (cls.name.endswith("Mixin") or cls.name == "CloudetAppWindow")):
            continue
        for node in ast.walk(cls):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
                yield node.attr, isinstance(node.ctx, ast.Store)


def test_no_attribute_probing_on_self():
    bad = []
    for path, tree in _modules():
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("hasattr", "getattr")
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "self"
                and isinstance(node.args[1], ast.Constant)
            ):
                bad.append(f"{path.name}:{node.lineno} {node.func.id}(self, {node.args[1].value!r})")
    assert not bad, "declare the attribute on WindowState and read it directly:\n" + "\n".join(bad)


def test_every_mixin_shares_window_state():
    for path, tree in _modules():
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name.endswith("Mixin"):
                bases = {b.id for b in node.bases if isinstance(b, ast.Name)}
                assert "WindowState" in bases, f"{path.name}: {node.name} must inherit WindowState"


def test_cross_mixin_attributes_are_declared():
    writers = collections.defaultdict(set)
    readers = collections.defaultdict(set)
    methods = set()
    for path, tree in _modules():
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods.add(node.name)
        for attr, store in _self_attrs(tree):
            (writers if store else readers)[attr].add(path.name)
    declared = set(dir(WindowState))
    undeclared = []
    for attr, wmods in writers.items():
        mixin_writers = wmods - COMPOSITION_ROOT
        other_readers = readers[attr] - wmods - COMPOSITION_ROOT
        shared = len(mixin_writers) > 1 or (mixin_writers and other_readers)
        if shared and attr not in declared and attr not in methods:
            undeclared.append(f"{attr}: written in {sorted(wmods)}, read in {sorted(other_readers)}")
    assert not undeclared, "shared between mixins but not declared on WindowState:\n" + "\n".join(sorted(undeclared))


def test_open_cloud_has_one_owner():
    owned = {"_cloud", "full_points", "grid", "_base_display_xyz", "cloud_path"}
    bad = []
    for path, tree in _modules():
        if path.name == "window_state.py":
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and node.attr in owned:
                bad.append(f"{path.name}:{node.lineno} .{node.attr} =")
    assert not bad, "use _set_cloud / _attach_to_cloud:\n" + "\n".join(bad)


def test_each_attribute_has_one_writer_module():
    writers = collections.defaultdict(set)
    for path, tree in _modules():
        if path.name == "main_window.py":  # composition root: initial values only
            continue
        for attr, store in _self_attrs(tree):
            if store:
                writers[attr].add(path.name)
    shared = {a: sorted(m) for a, m in writers.items() if len(m) > 1}
    assert not shared, "assign through the owner's method instead:\n" + "\n".join(
        f"{a}: {m}" for a, m in sorted(shared.items())
    )

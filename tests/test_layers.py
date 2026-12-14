"""The packages' layers (docs/dev/architecture.md): each imports only the layers below it, and nothing
below the GUI imports Qt or the 3D widgets. Lazy imports inside functions count too."""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path
from tests.support.source_files import python_sources

ROOT = Path(__file__).resolve().parents[1] / "cloudet"

ALLOWED = {
    "core": {"core"},
    "data": {"core", "data"},
    "surfaces": {"core", "data", "surfaces"},
    "mark": {"core", "data", "surfaces", "mark"},
    "register": {"core", "data", "surfaces", "mark", "register"},
    "measure": {"core", "data", "surfaces", "measure"},
    "migrate": {"core", "data", "migrate"},
    "gui": {"core", "data", "mark", "register", "measure", "migrate", "surfaces", "gui"},
}
GUI = ("PySide6", "pyvistaqt", "pyqtgraph", "shiboken6")


def _imports(path: Path):
    package = ".".join(path.parent.relative_to(ROOT.parent).parts)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = resolve_name("." * node.level + module, package)
            if node.module is None or module == "cloudet":
                yield from (f"{module}.{alias.name}" for alias in node.names)
            else:
                yield module


def test_imports_point_downward():
    """Each layer imports only the layers below."""
    bad = []
    for layer, allowed in ALLOWED.items():
        for path in python_sources(ROOT / layer):
            rel = str(path.relative_to(ROOT))
            for mod in _imports(path):
                parts = mod.split(".")
                if layer != "gui" and mod.startswith(GUI):
                    bad.append(f"{rel}: {mod} (Qt below the GUI)")
                elif parts[0] == "cloudet" and len(parts) > 1:
                    target = parts[1]
                    if target not in allowed:
                        bad.append(f"{rel}: {mod}")
    assert not bad, "imports across layers:\n" + "\n".join(bad)


def test_workspaces_share_common_widgets():
    """Workspaces share only the common widgets."""
    problems = []
    workspaces = {"mark", "register", "measure"}
    for source in sorted(workspaces | {"common"}):
        for path in python_sources(ROOT / "gui" / source):
            for module in _imports(path):
                parts = module.split(".")
                if source == "common" and parts[0] == "cloudet" and parts[1] in workspaces:
                    problems.append(f"{path.relative_to(ROOT)}: {module}")
                if parts[:2] == ["cloudet", "gui"] and len(parts) > 2 and parts[2] in workspaces - {source}:
                    problems.append(f"{path.relative_to(ROOT)}: {module}")
    assert not problems



def test_calculation_module_names_are_unique():
    # Package-level entry points and constants have conventional names.
    """Calculation modules have distinct names."""
    modules = [p.stem for layer in ALLOWED if layer != "gui" for p in python_sources(ROOT / layer, "*.py")
               if p.stem not in {"__init__", "constants"}]
    assert len(modules) == len(set(modules))


def test_cli_opens_window_on_request():
    """Import Qt only for a command that opens the window.

    The command line opens the window only when asked.
    """
    for path in python_sources(ROOT / "cli"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        top = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
        names = [alias.name for node in top if isinstance(node, ast.Import) for alias in node.names]
        names += [node.module for node in top if isinstance(node, ast.ImportFrom) and node.module]
        assert not [name for name in names if name.startswith(("cloudet.gui",) + GUI)], path.name


# Public names cloudet itself does not use, each with its reason. Do not add to this without one.
UNUSED_PUBLIC = {
    # Geometry, reduction and project operations covered without the window.
    ("register/reference_points.py", "edit_note"),
    ("measure/geometry.py", "axis_arrow_points"),
    ("register/tables.py", "judgement"),
    # Explicit recovery can restore to a caller-selected folder.
    ("data/record_backups.py", "restore_record_backup"),
    # Remove these when Measure uses the history, replay, and result key.
    ("data/operations/operation_history.py", "save_operation_history"),
    ("data/operations/operation_replay.py", "replay_operations"),
    ("data/operations/operation_results.py", "operation_result_key"),
    # The test runner subscribes to exceptions independently of the window.
    ("gui/common/errors.py", "add_listener"),
}


def _public_definitions():
    for path in python_sources(ROOT):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                yield str(path.relative_to(ROOT)), node.name


def _names_used():
    used = set()
    for path in python_sources(ROOT):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                used.add(node.attr)
            elif isinstance(node, ast.alias) and path.name != "__init__.py":  # a re-export is not a use
                used.add(node.name)
    return used


def test_public_definitions_are_used():
    """Keep test-only definitions out of the application package.

    Public definitions are used by cloudet.
    """
    used = _names_used()
    unused = {(relative, name) for relative, name in _public_definitions() if name not in used}
    assert unused <= UNUSED_PUBLIC, sorted(unused - UNUSED_PUBLIC)
    assert UNUSED_PUBLIC <= unused, f"used now, remove from UNUSED_PUBLIC: {sorted(UNUSED_PUBLIC - unused)}"

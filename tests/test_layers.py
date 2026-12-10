"""The packages' layers (docs/dev/architecture.md): each imports only the layers below it, and nothing
below the GUI imports Qt or the 3D widgets. Lazy imports inside functions count too."""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "cloudet"

ALLOWED = {
    "core": {"core"},
    "data": {"core", "data"},
    "mark": {"core", "data", "mark"},
    "register": {"core", "data", "mark", "register"},
    "measure": {"core", "data", "mark", "register", "measure"},
    "gui": {"core", "data", "mark", "register", "measure", "gui"},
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


def test_each_layer_imports_only_the_layers_below():
    bad = []
    for layer, allowed in ALLOWED.items():
        for path in sorted((ROOT / layer).rglob("*.py")):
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


def test_workspaces_share_only_the_common_widgets():
    problems = []
    for source, target in (("mark", "register"), ("register", "mark"), ("common", "mark"), ("common", "register")):
        for path in (ROOT / "gui" / source).rglob("*.py"):
            package = f"cloudet.gui.{target}"
            if any(name == package or name.startswith(package + ".") for name in _imports(path)):
                problems.append(str(path.relative_to(ROOT)))
    assert not problems



def test_calculation_modules_have_distinct_names():
    # Package-level entry points and constants have conventional names.
    modules = [p.stem for layer in ALLOWED if layer != "gui" for p in (ROOT / layer).glob("*.py")
               if p.stem not in {"__init__", "constants"}]
    assert len(modules) == len(set(modules))


def test_the_command_line_opens_the_window_only_when_asked():
    """Import Qt only for a command that opens the window."""
    for path in sorted(ROOT.glob("cli*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        top = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
        names = [alias.name for node in top if isinstance(node, ast.Import) for alias in node.names]
        names += [node.module for node in top if isinstance(node, ast.ImportFrom) and node.module]
        assert not [name for name in names if name.startswith(("cloudet.gui",) + GUI)], path.name


# Public names cloudet itself does not use, each with its reason. Do not add to this without one.
UNUSED_PUBLIC = {
    # the objects layer (prototype, 2026-12-01): writing and the picks' routing, for the GUI to come; the tests use them
    ("measure/pick_routing.py", "add_pick"),
    ("measure/pick_routing.py", "route_pick"),
    # Geometry, reduction and project operations covered without the window.
    ("measure/pick_routing.py", "face_geom"),
    ("register/reference_points.py", "edit_note"),
    ("measure/geometry.py", "axis_arrow_points"),
    ("measure/geometry.py", "line_segment_points"),
    ("measure/geometry.py", "plane_patch_corners"),
    ("measure/geometry.py", "project_point_to_line"),
    ("measure/multiscan.py", "named_face_plane"),
    ("measure/ops.py", "build_construct_step"),
    ("measure/ops.py", "form_values_from_step"),
    ("measure/pick.py", "merged_member"),
    ("measure/sticker_faces.py", "extract_group"),
    ("measure/sticker_faces.py", "sticker_groups"),
    ("register/tables.py", "judgement"),
    # Explicit recovery can restore to a caller-selected folder.
    ("data/record_backups.py", "restore_record_backup"),
    # The test runner subscribes to exceptions independently of the window.
    ("gui/common/errors.py", "add_listener"),
}


def _public_definitions():
    for path in sorted(ROOT.rglob("*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                yield str(path.relative_to(ROOT)), node.name


def _names_used():
    used = set()
    for path in ROOT.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                used.add(node.attr)
            elif isinstance(node, ast.alias) and path.name != "__init__.py":  # a re-export is not a use
                used.add(node.name)
    return used


def test_every_public_function_and_class_is_used_by_cloudet():
    """A function only the tests call is not part of cloudet: delete it, or move it to tests/support.py
    (a fixture writer, a reference implementation the code is checked against, a test double)."""
    used = _names_used()
    unused = {(rel, name) for rel, name in _public_definitions() if name not in used}
    assert unused <= UNUSED_PUBLIC, sorted(unused - UNUSED_PUBLIC)
    assert UNUSED_PUBLIC <= unused, f"used now, remove from UNUSED_PUBLIC: {sorted(UNUSED_PUBLIC - unused)}"

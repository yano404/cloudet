"""The packages' layers (docs/dev/architecture.md): each imports only the layers below it, and nothing
below cloudet.ui imports Qt or the 3D widgets. Lazy imports inside functions count too."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "cloudet"

ALLOWED = {
    "core": {"core"},
    "fit": {"core", "fit"},
    "project": {"core", "fit", "project"},
    "registration": {"core", "fit", "project", "registration"},
    "reduction": {"core", "fit", "project", "registration", "reduction"},
}
# Known exceptions, each with its reason. Do not add to this without one.
EXCEPTIONS = {
    # migrating an old project's markers file when the project is opened (lazy: no import cycle)
    ("project/schema.py", "registration"),
}
GUI = ("PySide6", "pyvistaqt", "pyqtgraph", "shiboken6")


def _imports(path: Path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module


def test_each_layer_imports_only_the_layers_below():
    bad = []
    for layer, allowed in ALLOWED.items():
        for path in sorted((ROOT / layer).rglob("*.py")):
            rel = str(path.relative_to(ROOT))
            for mod in _imports(path):
                parts = mod.split(".")
                if mod.startswith(GUI):
                    bad.append(f"{rel}: {mod} (Qt below cloudet.ui)")
                elif parts[0] == "cloudet" and len(parts) > 1:
                    target = parts[1]
                    if target not in allowed and (rel, target) not in EXCEPTIONS:
                        bad.append(f"{rel}: {mod}")
    assert not bad, "imports across layers:\n" + "\n".join(bad)


def test_the_exceptions_are_still_needed():
    for rel, target in EXCEPTIONS:
        assert any(m.startswith(f"cloudet.{target}") for m in _imports(ROOT / rel)), (rel, target)


def test_the_command_line_opens_the_window_only_when_asked():
    """cloudet.cli imports the GUI lazily (cloudet.app2, inside the command that opens it)."""
    tree = ast.parse((ROOT / "cli.py").read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [a.name for n in top if isinstance(n, ast.Import) for a in n.names]
    names += [n.module for n in top if isinstance(n, ast.ImportFrom) and n.module]
    assert not [m for m in names if m.startswith(("cloudet.ui", "cloudet.app2") + GUI)], names


# Public names cloudet itself does not use, each with its reason. Do not add to this without one.
UNUSED_PUBLIC = {
    # The record API is tested independently before the project formats adopt it.
    ("project/records.py", "read_record"),
    ("project/records.py", "record_input"),
    ("project/records.py", "write_record"),
    # the hook tests/ui_test_hooks.py uses to fail a test on any exception the window reports
    ("ui/errors.py", "add_listener"),
    # the objects layer (prototype, 2026-12-01): writing and the picks' routing, for the GUI to come; the tests use them
    ("objects/assign.py", "add_pick"),
    ("objects/assign.py", "route_pick"),
    # Geometry, reduction and project operations covered without the window.
    ("objects/assign.py", "face_geom"),
    ("objects/reference_points.py", "edit_note"),
    ("reduction/geometry.py", "axis_arrow_points"),
    ("reduction/geometry.py", "line_segment_points"),
    ("reduction/geometry.py", "plane_patch_corners"),
    ("reduction/geometry.py", "project_point_to_line"),
    ("reduction/multiscan.py", "named_face_plane"),
    ("reduction/ops.py", "build_construct_step"),
    ("reduction/ops.py", "form_values_from_step"),
    ("reduction/session.py", "preview_construct_step"),
    ("reduction/session.py", "write_recipe_json"),
    ("registration/measure_pick.py", "merged_member"),
    ("registration/sticker_faces.py", "extract_group"),
    ("registration/sticker_faces.py", "sticker_groups"),
    ("registration/tables.py", "judgement"),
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

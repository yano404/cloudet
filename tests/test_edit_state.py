"""The window's edit state is the model: read-only views, fit edit helpers, GUI caches."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.gui.project_state import ProjectState
from cloudet.mark.group_model import Group  # noqa: E402
from support import InMemoryRepository  # noqa: E402
from cloudet.gui.mark.edit_state import MarkEdits, EntityAux, entity_signature  # noqa: E402

# Attributes owned by ProjectModel; UI code reads them, never assigns them.
MODEL_OWNED = {
    "groups",
    "active_group_id",
    "next_group_id",
    "_tree_focus",
    "_active_plane_index",
    "_active_circle_index",
    "open_scan",
}


def test_ui_code_never_assigns_model_owned_state():
    ui = Path(__file__).resolve().parents[1] / "cloudet" / "ui"
    bad = []
    for path in sorted(ui.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for t in targets:
                if (
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"
                    and t.attr in MODEL_OWNED
                ):
                    bad.append(f"{path.name}:{node.lineno} self.{t.attr}")
    assert not bad, "edit state must change through ProjectModel commands:\n" + "\n".join(bad)


def _edits(groups):
    changes = []
    project = ProjectState()
    edits = MarkEdits(project, changed=changes.append, unreadable=lambda count, message: None)
    edits.open(InMemoryRepository({"s": tuple(groups)}))
    project.mark.open_scan("s")
    changes.clear()
    return edits, changes


def _fit():
    return {
        "planes": [
            {"plane_index": 0, "normal": [0.0, 0.0, 1.0], "d": 0.0},
            {"plane_index": 3, "normal": [0.0, 1.0, 0.0], "d": 1.0},
        ],
        "circles": [
            {"circle_index": 0, "center": [0, 0, 0], "normal": [0, 0, 1], "diameter_mm": 20.32,
             "support_plane_index": 0},
            {"circle_index": 1, "center": [9, 0, 0], "normal": [0, 0, 1], "diameter_mm": 20.32,
             "support_plane_index": 3},
        ],
    }


@pytest.fixture
def group_view():
    return _edits([Group(id=0, name="G0", indices=np.arange(4), fit=_fit())])


def test_group_properties_are_read_only(group_view):
    view, _ = group_view
    (group,) = view.groups
    assert group["visible"] and len(group["color"]) == 3
    with pytest.raises(TypeError):
        group["name"] = "x"
    with pytest.raises(TypeError):
        group["fit"]["planes"].append({})
    with pytest.raises(AttributeError):
        view.active_group_id = 1


def test_group_view_reflects_changes_to_the_model(group_view):
    view, changes = group_view
    assert view.groups is view.groups
    view.project.mark.set_hidden([0])
    assert not view.groups[0]["visible"] and len(changes) == 1


def test_entity_helpers_are_single_commands():
    w, changes = _edits([Group(id=0, name="G0", indices=np.arange(4), fit=_fit())])
    w.edit_entity(0, "plane", 3, name="wall")
    assert w.groups[0]["fit"]["planes"][1]["name"] == "wall"
    w.edit_entity(0, "plane", 3, name=None)
    assert "name" not in w.groups[0]["fit"]["planes"][1]
    assert w.append_entity(0, "circle", {"center": [1, 1, 0], "diameter_mm": 5.0}) == 2
    gone = w.remove_entities(0, "plane", [3])
    assert [p["plane_index"] for p in gone] == [3]
    fit = w.groups[0]["fit"]
    assert [p["plane_index"] for p in fit["planes"]] == [0]
    assert [c["circle_index"] for c in fit["circles"]] == [0, 2]  # circle on p3 dropped
    w.remove_entities(0, "plane", [0])
    assert w.groups[0]["fit"] is None
    assert len(changes) == 5
    with pytest.raises(KeyError):
        w.edit_entity(0, "plane", 9, name="x")


def test_entity_aux_keys_on_content_not_name():
    aux = EntityAux(max_entries=2)
    p = {"plane_index": 0, "normal": [0.0, 0.0, 1.0], "d": 0.5, "inlier_local": np.arange(5)}
    aux.slot("s", p)["uv"] = 1
    renamed = {**p, "name": "floor", "uv": "ignored"}
    assert aux.slot("s", renamed)["uv"] == 1
    refit = {**p, "d": 0.6}
    assert aux.slot("s", refit) == {}
    assert aux.slot("other", p) == {}  # scoped per scan
    assert entity_signature(p) == entity_signature(dict(Group(id=0, name="", indices=[], fit={"planes": [p]}).fit["planes"][0]))
    aux.slot("x", {"plane_index": 9})
    assert len(aux._slots) == 2  # bounded

"""The window's edit state is the model: read-only views, fit edit helpers, GUI caches."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.gui.project_state import ProjectState
from cloudet.mark.plane_model import PlaneRegion  # noqa: E402
from tests.support.project_records import InMemoryRepository  # noqa: E402
from cloudet.gui.mark.edit_state import MarkEdits, EntityAux, entity_signature  # noqa: E402
from tests.support.source_files import python_sources

# Attributes owned by ProjectModel; UI code reads them, never assigns them.
MODEL_OWNED = {
    "planes",
    "active_plane_id",
    "next_plane_id",
    "_tree_focus",
    "_active_plane_index",
    "_active_circle_index",
    "open_scan",
}


def test_ui_never_writes_model_state():
    """Ui code never assigns model owned state."""
    ui = Path(__file__).resolve().parents[3] / "cloudet" / "gui" / "mark"
    bad = []
    for path in python_sources(ui, "*.py"):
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
        "plane": {"normal": [0.0, 0.0, 1.0], "d": 0.0},
        "circles": [
            {"circle_index": 0, "center": [0, 0, 0], "normal": [0, 0, 1], "diameter_mm": 20.32},
            {"circle_index": 1, "center": [9, 0, 0], "normal": [0, 0, 1], "diameter_mm": 20.32},
        ],
    }


@pytest.fixture
def group_view():
    return _edits([PlaneRegion(id=0, name="p0", indices=np.arange(4), fit=_fit())])


def test_group_properties_are_read_only(group_view):
    view, _ = group_view
    (group,) = view.planes
    assert group["visible"] and len(group["color"]) == 3
    with pytest.raises(TypeError):
        group["name"] = "x"
    with pytest.raises(TypeError):
        group["fit"]["plane"]["d"] = 2.0
    with pytest.raises(AttributeError):
        view.active_plane_id = 1


def test_group_view_follows_model(group_view):
    """Group view reflects changes to the model."""
    view, changes = group_view
    assert view.planes is view.planes
    view.project.mark.set_hidden([0])
    assert not view.planes[0]["visible"] and len(changes) == 1


def test_editing_a_circle_is_one_command(group_view):
    edits, changes = group_view
    edits.edit_entity(0, "circle", 1, name="marker")
    assert edits.planes[0]["fit"]["circles"][1]["name"] == "marker"
    assert len(changes) == 1


def test_removing_circle_keeps_plane(group_view):
    """Removing a circle preserves the plane."""
    edits, _ = group_view
    edits.remove_entities(0, "circle", [1])
    fit = edits.planes[0]["fit"]
    assert fit["plane"]["d"] == 0
    assert [circle["circle_index"] for circle in fit["circles"]] == [0]


def test_entity_aux_keys_on_content_not_name():
    aux = EntityAux(max_entries=2)
    p = {"normal": [0.0, 0.0, 1.0], "d": 0.5, "inlier_local": np.arange(5)}
    aux.slot("s", p)["uv"] = 1
    renamed = {**p, "name": "floor", "uv": "ignored"}
    assert aux.slot("s", renamed)["uv"] == 1
    refit = {**p, "d": 0.6}
    assert aux.slot("s", refit) == {}
    assert aux.slot("other", p) == {}  # scoped per scan
    assert entity_signature(p) == entity_signature(dict(PlaneRegion(id=0, name="", indices=[], fit={"plane": p}).fit["plane"]))
    aux.slot("x", {"d": 9})
    assert len(aux._slots) == 2  # bounded

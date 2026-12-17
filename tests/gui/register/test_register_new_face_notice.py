"""Use the right count forms in Register's New face confirmation."""

import pytest
from PySide6.QtWidgets import QDialog

from cloudet.data.object_faces import Face, Obj
from cloudet.data.object_storage import objects_path, save_objects
from cloudet.data.objects import Objects
from cloudet.data.operations.operation_history import operation_history_path
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.gui.common import render_surface
from tests.support.register_testbed import open_window
from tests.support.survey_testbed import picked_project
from tests.support.window_actions import wait_for_result


@pytest.mark.parametrize(("selected", "expected"), [
    (("P1",), ["Move 1 selected photogrammetry point.", "Housing › Panel: 1 point remains"]),
    (("P6", "P1", "P3", "P2"), ["Move 4 selected photogrammetry points.", "Housing › Panel: 0 points remain",
                              "Housing › Rim: 1 point remains", "Housing › Lid: 2 points remain"]),
], ids=["one", "several"])
def test_new_face_counts_selected_and_remaining_points(tmp_path, qtbot, monkeypatch, selected, expected):
    def unavailable(*args, **kwargs):
        raise OSError("3D unavailable")

    monkeypatch.setattr(render_surface, "create_render_view", unavailable)
    picked_project(tmp_path)
    save_objects(tmp_path, Objects([Obj("housing", "Housing", faces=[
        Face("panel", "Panel", photo=("P1", "P2")),
        Face("ring", "Rim", photo=("P6", "P7")),
        Face("top", "Lid", photo=("P3", "P4", "P5")),
    ])]))
    photo = save_photogrammetry(tmp_path, PhotoSet([PhotoPoint(f"P{number}", (float(number), 0., 0.))
                                                  for number in range(1, 8)]))
    paths = objects_path(tmp_path), photo
    before = [path.read_bytes() for path in paths]
    prompts = []

    def cancel(dialog):
        prompts.append((dialog.windowTitle(), dialog.labelText().splitlines()))
        return QDialog.Rejected

    with open_window(qtbot, tmp_path) as window:
        monkeypatch.setattr(window.dialogs, "run", cancel)
        panes = window.register_panes
        tab = panes.objects_tab
        panes.tabs.setCurrentWidget(tab.page)
        wait_for_result(qtbot, lambda: tab._loaded is not None)
        tab.scene_actions.edits.new_face(tab._loaded, selected, "Housing")

    assert prompts == [("New face under Housing", [*expected, "Face name"])]
    assert [path.read_bytes() for path in paths] == before
    assert not operation_history_path(tmp_path).exists()

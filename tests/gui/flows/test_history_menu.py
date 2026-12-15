"""Undo edits through the menu after the project window is reopened."""

import pytest
from PySide6.QtWidgets import QDialog

from cloudet.data.face_acquisition import load_face_acquisition
from cloudet.data.object_storage import load_objects
from cloudet.data.files import FileVersion
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.photogrammetry import load_photogrammetry, photogrammetry_path
from cloudet.measure.editable_recipe import add_operation, recipe_from_result
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import save_survey_recipe
from cloudet.register.photo_history import exclude_points_and_pairs
from tests.data.test_photo_point_exclusions import paired_photo_points, two_photo_points
from tests.measure.test_find_faces import find, search_project
from tests.measure.test_measure_assembly import fitted
from tests.support.register_testbed import open_window
from tests.support.window_actions import wait_for_result


@pytest.mark.rendering
def test_undo_import_keeps_the_earlier_find(qtbot, search_project, monkeypatch):
    root = search_project
    found = find(root)
    before = load_photogrammetry(root)
    table = root / "replacement.csv"
    table.write_text("name,x,y,z\nP1,1,2,3\n")
    with open_window(qtbot, root) as window:
        monkeypatch.setattr(window.dialogs, "run", lambda _dialog: QDialog.Accepted)
        window.register_panes.inputs.read_photogrammetry_file(table)
        table.unlink()
        assert window.edit_history.action.text() == "Undo Import photogrammetry"
        window.edit_history.action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and load_photogrammetry(root) == before)

    assert load_photogrammetry(root) == before
    assert load_face_acquisition(root, found.solution).result_key == found.result_key
    assert read_operation_history(root).latest_undo_candidate().kind == "measure.find"


@pytest.mark.rendering
def test_catalogue_edit_survives_reopen(qtbot, fitted):
    root, _, _ = fitted
    with open_window(qtbot, root) as window:
        window.register_panes.objects_tab.actions.edit("rename face", "right", "Toward probe")
    with open_window(qtbot, root) as window:
        assert window.edit_history.action.isEnabled()
        window.edit_history.action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

    assert load_objects(root).face("right").name == "Right"


@pytest.mark.rendering
def test_build_edit_survives_reopen(qtbot, fitted):
    root, before, faces = fitted
    recipe = add_operation(recipe_from_result(before), action="offset", name="Allowance",
                           choices={"plane": faces["right"]}, values={"distance_mm": 4.5})
    save_survey_recipe(root, before, recipe)

    with open_window(qtbot, root) as window:
        assert window.edit_history.action.isEnabled()
        window.edit_history.action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

    current = load_active_survey(root)
    assert current.is_current
    assert "Allowance" not in current.body["assembly"]["planes"]


@pytest.mark.rendering
def test_photo_exclusion_survives_reopen(qtbot, paired_photo_points):
    root = paired_photo_points
    version = FileVersion.at_path(photogrammetry_path(root))
    exclude_points_and_pairs(root, ("A",), expected_version=version)

    with open_window(qtbot, root) as window:
        assert window.edit_history.action.isEnabled()
        window.edit_history.action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and load_photogrammetry(root).get("A").use)

    assert load_photogrammetry(root).get("A").use

"""Keep Undo and Redo in the current project window."""

import pytest
from PySide6.QtWidgets import QDialog

from cloudet.data.face_acquisition import load_face_acquisition
from cloudet.data.object_storage import load_objects
from cloudet.data.files import FileVersion
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.photogrammetry import load_photogrammetry, photogrammetry_path
from cloudet.measure.measure_records import load_active_survey
from cloudet.data.survey.build_commands import result_command
from cloudet.measure.survey_workflow import save_survey_build
from cloudet.register.photo_history import exclude_points_and_pairs
from tests.data.test_photo_point_exclusions import paired_photo_points, two_photo_points
from tests.measure.test_find_faces import find, search_project
from tests.support.survey_testbed import fitted_survey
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
        window.guard(lambda: window.register_panes.inputs.read_photogrammetry_file(table), workspace="register")
        table.unlink()
        assert window.edit_history.action.text() == "Undo Import photogrammetry"
        window.edit_history.action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and load_photogrammetry(root) == before)

    assert load_photogrammetry(root) == before
    assert load_face_acquisition(root, found.solution).result_key == found.result_key
    assert read_operation_history(root).operations[-1].kind == "measure.find"


@pytest.mark.rendering
def test_reopen_clears_saved_catalogue_edit(qtbot, fitted_survey):
    root, _, _ = fitted_survey
    with open_window(qtbot, root) as window:
        window.guard(lambda: window.register_panes.objects_tab.actions.edit("rename face", "right", "Toward probe"),
                     workspace="register")
        assert window.edit_history.action.isEnabled()
    with open_window(qtbot, root) as window:
        assert not window.edit_history.action.isEnabled()
        assert not window.edit_history.redo_action.isEnabled()

    assert load_objects(root).face("right").name == "Toward probe"


@pytest.mark.rendering
def test_reopen_keeps_build_result(qtbot, fitted_survey):
    root, before, faces = fitted_survey
    command = result_command("offset", "Allowance", {"plane": faces["right"]}, {"distance_mm": 4.5})
    save_survey_build(root, before, command)

    with open_window(qtbot, root) as window:
        assert not window.edit_history.action.isEnabled()

    current = load_active_survey(root)
    assert current.is_current
    assert "Allowance" in current.body["assembly"]["planes"]


@pytest.mark.rendering
def test_open_cannot_undo_a_cli_edit(qtbot, paired_photo_points):
    root = paired_photo_points
    version = FileVersion.at_path(photogrammetry_path(root))
    exclude_points_and_pairs(root, ("A",), expected_version=version)

    with open_window(qtbot, root) as window:
        assert not window.edit_history.action.isEnabled()

    assert not load_photogrammetry(root).get("A").use


@pytest.mark.rendering
def test_rename_can_be_redone(qtbot, fitted_survey):
    root, _, _ = fitted_survey
    with open_window(qtbot, root) as window:
        editor = window.register_panes.objects_tab.actions
        window.guard(lambda: editor.edit("rename face", "right", "Toward probe"), workspace="register")
        window.edit_history.action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
        assert load_objects(root).face("right").name == "Right"

        window.edit_history.redo_action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

        assert load_objects(root).face("right").name == "Toward probe"


@pytest.mark.rendering
def test_next_edit_discards_redo(qtbot, fitted_survey):
    root, _, _ = fitted_survey
    with open_window(qtbot, root) as window:
        editor = window.register_panes.objects_tab.actions
        window.guard(lambda: editor.edit("rename face", "right", "Toward probe"), workspace="register")
        window.edit_history.action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)
        assert window.edit_history.redo_action.isEnabled()

        window.guard(lambda: editor.edit("rename face", "right", "Near probe"), workspace="register")

        assert not window.edit_history.redo_action.isEnabled()


@pytest.mark.rendering
def test_refuses_an_external_record_change(qtbot, fitted_survey):
    root, _, _ = fitted_survey
    with open_window(qtbot, root) as window:
        editor = window.register_panes.objects_tab.actions
        window.guard(lambda: editor.edit("rename face", "right", "Toward probe"), workspace="register")
        save_markers(root, MarkerSet([Observation("first", "C1", (1., 2., 3.))]))

        window.edit_history.action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

        assert not window.edit_history.action.isEnabled()
        assert not window.edit_history.redo_action.isEnabled()
        assert load_objects(root).face("right").name == "Toward probe"


@pytest.mark.rendering
def test_measure_can_undo_a_register_edit(qtbot, fitted_survey):
    root, _, _ = fitted_survey
    with open_window(qtbot, root) as window:
        editor = window.register_panes.objects_tab.actions
        window.guard(lambda: editor.edit("rename face", "right", "Toward probe"), workspace="register")
        window.set_workspace("measure")
        wait_for_result(qtbot, lambda: not window.job_queue.active and not window.job_queue.sequence.busy)

        assert window.edit_history.action.text() == "Undo Rename face"
        window.edit_history.action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy)

        assert load_objects(root).face("right").name == "Right"

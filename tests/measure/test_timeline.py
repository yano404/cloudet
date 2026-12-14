"""Replay Measure history, including revisions and dependent Build steps."""

import pytest

from cloudet.data.object_storage import load_objects
from cloudet.data.operations.operation_controls import DELETE_OPERATION, EDIT_OPERATION, SUPPRESS_OPERATION
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.measure.editable_recipe import available_geometry
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.timeline import measure_timeline, preview_measure_action
from cloudet.measure.timeline_changes import change_measure_action, undo_measure_action
from cloudet.measure.timeline_retarget import build_face_edit
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.measure.test_measure_assembly import _save_offset, fitted


@pytest.fixture
def dependent_build(fitted):
    root, record, faces = fitted
    _save_offset(root, record, faces["left"], "Clearance")
    record = load_active_survey(root)
    faces = {face.identity: face for face in available_geometry(record, {})}
    _save_offset(root, record, faces["Clearance"], "Allowance")
    _save_offset(root, load_active_survey(root), faces["right"], "Independent")
    history, rows = measure_timeline(root)
    return root, history, rows


def test_prefix_shows_the_selected_edit(fitted):
    root, _, _ = fitted
    edit_objects(root, "rename face", "left", "Boundary", authored="measure")
    edit_objects(root, "rename face", "left", "Working face", authored="measure")
    history, rows = measure_timeline(root)

    past = preview_measure_action(root, history.history_version, rows[0].operation.identity)

    assert past.objects.face("left").name == "Boundary"
    assert load_objects(root).face("left").name == "Working face"


def test_delete_skips_only_its_dependants(dependent_build):
    root, history, rows = dependent_build

    updated = change_measure_action(root, history.history_version, rows[0].operation.identity, DELETE_OPERATION)

    _, visible = measure_timeline(root)
    assert [row.status for row in visible] == [OperationStatus.UNAVAILABLE, OperationStatus.APPLIED]
    assert "Independent" in updated.record.body["assembly"]["planes"]


def test_undo_restores_the_deleted_step(dependent_build):
    root, history, rows = dependent_build
    change_measure_action(root, history.history_version, rows[0].operation.identity, DELETE_OPERATION)
    deletion = read_operation_history(root).operations[-1]

    restored = undo_measure_action(root, deletion.identity)

    assert "Allowance" in restored.record.body["assembly"]["planes"]


def test_unsuppress_reapplies_dependants(dependent_build):
    root, history, rows = dependent_build
    identity = rows[0].operation.identity
    change_measure_action(root, history.history_version, identity, SUPPRESS_OPERATION, {"suppressed": True})
    revised, _ = measure_timeline(root)

    restored = change_measure_action(root, revised.history_version, identity, SUPPRESS_OPERATION, {"suppressed": False})

    assert "Allowance" in restored.record.body["assembly"]["planes"]


def test_can_rebind_an_unavailable_face(fitted):
    root, record, faces = fitted
    _save_offset(root, record, faces["left"], "Clearance")
    edit_objects(root, "delete face", "left", authored=True)
    history, rows = measure_timeline(root)
    assert rows[0].status is OperationStatus.UNAVAILABLE
    replacement = build_face_edit(rows[0].operation, "right")

    updated = change_measure_action(root, history.history_version, rows[0].operation.identity, EDIT_OPERATION, replacement)

    assert "Clearance" in updated.record.body["assembly"]["planes"]

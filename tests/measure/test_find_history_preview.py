"""A historical preview must use its confirmed Find or disclose missing evidence."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.data.face_acquisition import (
    CONFIRMED_ACQUISITION, FACE_ACQUISITION, cached_face_acquisition_path, confirmed_acquisition_path,
    face_acquisition_path,
)
from cloudet.data.files import json_digest
from cloudet.data.operations.operation_history import FIND_ACTION, operation_history_path, read_operation_history
from cloudet.data.project_updates import capture_project_edit
from cloudet.data.records import read_record, write_record
from cloudet.data.settings import load_settings, save_settings
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import result_path
from cloudet.measure.find_faces import find_faces
from cloudet.measure.inspection import inspect_faces
from cloudet.measure.history.changes import TimelineCommand, change_measure_action, retarget_measure_action
from cloudet.measure.history.rows import preview_measure_action
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.review_projection import read_face_plots
from cloudet.measure.survey_workflow import run_survey
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.measure.test_find_confirmed_contents import acquired_project
from tests.support.survey_testbed import picked_project


_ACTIVE_FIND_NOTICE = "Saved Find result missing. Showing the current Find result with the same key."


def _find_row(root):
    return next(row for row in read_operation_history(root).operations if row.kind == FIND_ACTION)


def _preview(root, row):
    return preview_measure_action(root, read_operation_history(root).history_version, row.identity)


def _file_state(*paths):
    return tuple(path.read_bytes() if path.is_file() else None for path in paths)


def test_same_verified_active_find_supplies_a_preview_without_restoring_the_missing_index(acquired_project):
    root, found, active, retained = acquired_project
    run_survey(root)
    row = _find_row(root)
    original = _preview(root, row)
    assert original.record.face("top").sources
    retained.unlink()
    paths = (active, retained, operation_history_path(root), result_path(root, found.solution))
    before = _file_state(*paths)

    fallback = _preview(root, row)

    assert fallback.record.body == original.record.body and not original.limitation
    assert fallback.limitation == _ACTIVE_FIND_NOTICE
    assert _file_state(*paths) == before and not retained.exists()
    with pytest.raises(InvalidMeasurement, match="original Find result and its input evidence are missing"):
        retarget_measure_action(root, read_operation_history(root).history_version, row.identity, ("find",), ("top",))
    assert _file_state(*paths) == before


def test_timeline_presents_fallback_points_with_the_existing_status_message(acquired_project):
    pytest.importorskip("PySide6")
    from cloudet.gui.measure.timeline_view import TimelineView

    root, found, _, retained = acquired_project
    row = _find_row(root)
    archived = _preview(root, row)
    retained.unlink()
    fallback = _preview(root, row)
    shown, messages = [], []
    view = SimpleNamespace(rows=[SimpleNamespace(number=1)], window=SimpleNamespace(
        project_state=SimpleNamespace(view=SimpleNamespace(adjustment_id=found.solution)),
        status=lambda message, **_: messages.append(message),
    ))

    def show(state):
        view.preview = state
        shown.append(state.record.face("top").sources)

    view._show_preview_state = show
    for state in (archived, fallback):
        TimelineView._present_preview(view, SimpleNamespace(root=root, number=1), SimpleNamespace(error=None, result=state))

    assert shown == [archived.record.face("top").sources] * 2 and shown[0]
    assert messages == ["State after 1 of 1", f"State after 1 of 1 · {_ACTIVE_FIND_NOTICE}"]
    assert not retained.exists()


def test_preview_never_substitutes_a_different_active_key(acquired_project):
    root, old, active, retained = acquired_project
    row = _find_row(root)
    settings = load_settings(root)
    save_settings(root, replace(settings, detection=replace(settings.detection, seed=settings.detection.seed + 1)))
    new = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    assert new.result_key != old.result_key and new.faces["top"].sources
    retained.unlink()
    paths = (active, retained, operation_history_path(root), result_path(root, old.solution))
    before = _file_state(*paths)

    preview = _preview(root, row)

    assert preview.record is None and "saved Find result is unavailable" in preview.limitation
    assert _file_state(*paths) == before


def test_preview_plots_and_findings_use_the_retained_find(acquired_project):
    root, old, active, retained = acquired_project
    run_survey(root)
    row = _find_row(root)
    original = _preview(root, row)
    rules = load_settings(root).rules
    original_plots = read_face_plots(root, original.record, "top", catalogue=original.catalogue)
    original_findings = inspect_faces(root, original.record, rules, cancelled=lambda: False,
                                     catalogue=original.catalogue)
    settings = load_settings(root)
    save_settings(root, replace(settings, detection=replace(settings.detection, seed=settings.detection.seed + 1)))
    current = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    assert current.result_key != old.result_key
    # Keep the newer Find active while restoring the conditions of the retained fit.
    save_settings(root, settings)
    paths = (active, retained, operation_history_path(root), result_path(root, old.solution))
    before = _file_state(*paths)

    state = _preview(root, row)
    assert state.catalogue.result_key == old.result_key
    assert not state.catalogue.preview_find.from_active
    plots = read_face_plots(root, state.record, "top", catalogue=state.catalogue)
    findings = inspect_faces(root, state.record, rules, cancelled=lambda: False, catalogue=state.catalogue)

    np.testing.assert_array_equal(plots.residuals.point_residuals_mm, original_plots.residuals.point_residuals_mm)
    assert tuple(issue.key for issue in findings.issues) == tuple(issue.key for issue in original_findings.issues)
    assert findings.approved == original_findings.approved
    assert _file_state(*paths) == before


@pytest.mark.parametrize("missing_proof", ["point cloud version", "target face", "face inputs"])
def test_same_active_key_with_incomplete_evidence_is_insufficient_for_preview(acquired_project, missing_proof):
    root, found, active, retained = acquired_project
    row = _find_row(root)
    retained.unlink()
    confirmed = confirmed_acquisition_path(root, found.solution, found.result_key)
    record = read_record(confirmed, CONFIRMED_ACQUISITION)
    pointer = read_record(active, FACE_ACQUISITION)
    body = record["body"]
    if missing_proof == "point cloud version":
        del body["scan_input_version"]
    elif missing_proof == "target face":
        del body["faces"]["top"]
        del pointer["body"]["candidates"]["top"]
    else:
        body["faces"]["top"]["inputs"] = {}
    write_record(confirmed, CONFIRMED_ACQUISITION, body, root=root, inputs=record["inputs"])
    pointer["body"]["confirmed_sha256"] = json_digest(body, separators=(",", ":"), ensure_ascii=False)
    write_record(active, FACE_ACQUISITION, pointer["body"], root=root, inputs=pointer["inputs"])
    paths = (active, retained, confirmed, operation_history_path(root), result_path(root, found.solution))
    before = _file_state(*paths)

    preview = _preview(root, row)

    assert preview.record is None and preview.limitation
    assert "confirmed contents" not in preview.limitation
    assert _file_state(*paths) == before


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_damaged_attachment_shared_with_confirmed_points_makes_active_fallback_unavailable(acquired_project, damage):
    root, found, active, retained = acquired_project
    row = _find_row(root)
    confirmed = confirmed_acquisition_path(root, found.solution, found.result_key)
    body = read_record(confirmed, CONFIRMED_ACQUISITION)["body"]
    candidates = read_record(active, FACE_ACQUISITION)["body"]["candidates"]["top"]
    face = body["faces"]["top"]
    source = face["sources"][0]
    attachment = active.parent / source["region"]["file"]
    assert attachment.is_file()
    assert any(item["region"]["file"] == source["region"]["file"] for item in candidates["sources"])
    retained.unlink()
    if damage == "missing":
        attachment.unlink()
    else:
        np.save(attachment, np.array([1, 3], dtype=np.int64))
    paths = (active, retained, confirmed, operation_history_path(root), result_path(root, found.solution), attachment)
    before = _file_state(*paths)

    preview = _preview(root, row)

    assert preview.record is None and "saved Find points could not be read" in preview.limitation
    assert _file_state(*paths) == before


@pytest.mark.parametrize("run_find", [False, True])
def test_preview_preserves_manual_points_with_no_find_or_a_verified_zero_result(tmp_path, run_find):
    root = tmp_path
    picked_project(root)
    if run_find:
        found = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
        assert found.faces["front"].sources == ()
        row = _find_row(root)
        cached_face_acquisition_path(root, found.solution, found.result_key).unlink()
    else:
        edit_objects(root, "rename face", "front", "Manual front", workspace="measure")
        row = read_operation_history(root).operations[-1]

    preview = _preview(root, row)

    assert preview.limitation == (_ACTIVE_FIND_NOTICE if run_find else "")
    assert preview.record.face("front").sources == ("scan: P (2,500 points)",)


def test_missing_active_file_leaves_the_retained_preview_intact(acquired_project):
    root, found, active, retained = acquired_project
    run_survey(root)
    row = _find_row(root)
    historical = _preview(root, row)
    active.unlink()
    paths = (active, retained, operation_history_path(root), result_path(root, found.solution))
    before = _file_state(*paths)

    assert not load_active_survey(root).is_current
    current = _preview(root, row)
    assert current.record.body == historical.record.body and not current.limitation
    assert _file_state(*paths) == before


def test_undo_keeps_the_keyed_confirmation_available_for_the_restored_selection(acquired_project):
    root, found, active, retained = acquired_project
    run_survey(root)
    row = _find_row(root)
    paths = (active, retained, operation_history_path(root), result_path(root, found.solution))
    old = _file_state(*paths)
    with capture_project_edit(root) as edit:
        change_measure_action(root, read_operation_history(root).history_version, row.identity,
                              TimelineCommand.SUPPRESS, {"suppressed": True})
    changed = _file_state(*paths)
    assert changed[0] is None and changed[1] == old[1]

    edit.restore_records(undo=True)
    assert _file_state(*paths) == old and not _preview(root, row).limitation
    edit.restore_records(undo=False)
    assert _file_state(*paths) == changed

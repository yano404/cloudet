"""Reselect saved Find results without borrowing point evidence or an old fit."""

from dataclasses import replace

import pytest

from cloudet.data.face_acquisition import cached_face_acquisition_path, face_acquisition_path, prepare_acquisition_write
from cloudet.data.files import content_digest, track_publications
from cloudet.data.input_versions import measurement_input_version
from cloudet.data.object_storage import load_objects, objects_path
from cloudet.data.operations.find_history import FIND_POINTS_UNRECORDED, find_result_key
from cloudet.data.operations.operation_history import (
    FIND_ACTION, OPERATION_HISTORY, operation_history_path, read_operation_history,
)
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.project_updates import capture_project_edit
from cloudet.data.records import InvalidRecord, read_record, write_record
from cloudet.data.survey.assembly_rows import measured_face_rows
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import result_path
from cloudet.measure.face_inputs import FaceInputAudit, measured_faces
from cloudet.measure.find_faces import find_faces
from cloudet.measure.history import changes
from cloudet.measure.history.changes import TimelineCommand, change_measure_action
from cloudet.measure.history.rows import measure_timeline, preview_measure_action
from cloudet.measure.measure_export import export_measure, geometry_summary_path
from cloudet.measure.measure_records import MEASURE_RESULTS, load_active_survey, read_recorded_survey
from cloudet.measure.survey_workflow import run_survey
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.survey_testbed import photogrammetry_search_project


@pytest.fixture
def saved_selection(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    photogrammetry_search_project(root)
    acquisition = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    run_survey(root)
    history = read_operation_history(root)
    current = history.operations[-1]
    legacy = record_operation(FIND_ACTION, targets=current.targets, values={
        key: value for key, value in current.values.items() if key not in ("scans", "scan_inputs")
    })
    legacy = replace(legacy, suppressed=True)
    key = find_result_key(legacy)
    old_result = replace(acquisition, result_key=key)
    assert old_result.scan_input_version == acquisition.scan_input_version and old_result.scan_input_version
    prepared = prepare_acquisition_write(root, old_result, active=False)
    prepared.store(root, inputs=())
    history = history.appending((legacy,))
    write_record(operation_history_path(root), OPERATION_HISTORY, history.record_values(), root=root)
    return root, history, legacy, acquisition.solution, key


def _select_legacy(saved_selection, *, cancelled=None):
    root, history, legacy, _, _ = saved_selection
    return change_measure_action(root, history.history_version, legacy.identity, TimelineCommand.SUPPRESS,
                                 {"suppressed": False}, cancelled=cancelled)


def test_reselecting_old_find_keeps_undo_and_refuses_its_unverified_points(saved_selection, monkeypatch):
    root, _, legacy, solution, key = saved_selection
    active = face_acquisition_path(root, solution)
    retained = cached_face_acquisition_path(root, solution, key)
    result = result_path(root, solution)
    history = operation_history_path(root)
    before = active.read_bytes(), result.read_bytes(), history.read_bytes()
    original = load_active_survey(root)
    assert original.is_current and measured_face_rows(original)
    calls = []
    calculate = changes.run_survey

    def track_refit(*args, **kwargs):
        calls.append(True)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(changes, "run_survey", track_refit)
    with capture_project_edit(root) as edit:
        selected = _select_legacy(saved_selection)
    assert not calls and selected.record is not None and not selected.record.is_current
    assert active.read_bytes() == retained.read_bytes()
    assert result.read_bytes() == before[1] and result not in edit.changed_paths
    reread = read_recorded_survey(root, solution, validate_current=True)
    assert not reread.is_current and not load_active_survey(root).is_current
    assert not measured_face_rows(reread)
    shown, rows = measure_timeline(root)
    assert rows[-1].operation.identity == legacy.identity and rows[-1].status is OperationStatus.APPLIED
    assert rows[-1].geometry_unavailable
    with pytest.raises(InvalidRecord, match="does not record the source scans"):
        preview_measure_action(root, shown.history_version, legacy.identity)
    audit = FaceInputAudit()
    (_, face), = measured_faces(root, solution, load_objects(root), audit=audit)
    assert not face.picks() and FIND_POINTS_UNRECORDED in audit.acquisition_warnings["top"]
    output = root.parent / "geometry.json"
    for selection in ("", solution):
        with pytest.raises(InvalidMeasurement, match="measured inputs changed"):
            export_measure(root, output, solution=selection)
    assert not output.exists() and not geometry_summary_path(output).exists()
    assert result.read_bytes() == before[1]

    edit.restore_records(undo=True)
    assert (active.read_bytes(), result.read_bytes(), history.read_bytes()) == before
    assert load_active_survey(root).is_current
    edit.restore_records(undo=False)
    assert not load_active_survey(root).is_current and active.read_bytes() == retained.read_bytes()


def test_result_with_the_same_unrecorded_find_is_not_current(saved_selection):
    root, _, _, solution, _ = saved_selection
    _select_legacy(saved_selection)
    result = result_path(root, solution)
    active = face_acquisition_path(root, solution)
    record = read_record(result, MEASURE_RESULTS)
    relative = active.relative_to(root).as_posix()
    receipt, = (entry for entry in record["inputs"] if entry["path"] == relative)
    data = active.read_bytes()
    receipt["digest"] = content_digest(data)
    receipt["values"] = measurement_input_version(root, receipt, data)
    write_record(result, MEASURE_RESULTS, record["body"], root=root, inputs=record["inputs"])
    before = result.read_bytes()

    reread = load_active_survey(root)
    assert reread.outdated_inputs == (FIND_POINTS_UNRECORDED,)
    assert not measured_face_rows(reread)
    output = root.parent / "geometry.json"
    with pytest.raises(InvalidMeasurement, match="measured inputs changed"):
        export_measure(root, output)
    assert not output.exists() and result.read_bytes() == before


@pytest.mark.parametrize("fault", ["missing cached result", "failed selection publication", "cancelled after selection"])
def test_failed_saved_find_reselection_preserves_records(saved_selection, fault):
    root, _, _, solution, key = saved_selection
    active = face_acquisition_path(root, solution)
    retained = cached_face_acquisition_path(root, solution, key)
    if fault == "missing cached result":
        retained.unlink()
    written = []
    paths = (active, result_path(root, solution), objects_path(root), operation_history_path(root), retained)
    before = {path: path.read_bytes() if path.is_file() else None for path in paths}

    def stop_on_selection(_source, destination):
        if destination == active and not written:
            written.append(destination)
            if fault == "failed selection publication":
                raise OSError("selected Find could not be published")

    with track_publications(stop_on_selection):
        if fault == "missing cached result":
            with pytest.raises(InvalidMeasurement, match="saved Find result is unavailable"):
                _select_legacy(saved_selection)
        elif fault == "failed selection publication":
            with pytest.raises(OSError, match="selected Find could not be published"):
                _select_legacy(saved_selection)
        else:
            assert _select_legacy(saved_selection, cancelled=lambda: bool(written)) is None
    assert written == ([] if fault == "missing cached result" else [active])
    assert before == {path: path.read_bytes() if path.is_file() else None for path in paths}
    assert load_active_survey(root).is_current


def test_manual_history_edit_refits_the_unchanged_verified_find_key(saved_selection, monkeypatch):
    root, history, legacy, solution, legacy_key = saved_selection
    active = face_acquisition_path(root, solution)
    current_bytes = active.read_bytes()
    history = history.replacing(legacy.identity, replace(legacy, suppressed=False))
    write_record(operation_history_path(root), OPERATION_HISTORY, history.record_values(), root=root)
    assert current_bytes != cached_face_acquisition_path(root, solution, legacy_key).read_bytes()
    assert load_active_survey(root).is_current
    edit_objects(root, "rename face", "top", "Renamed", workspace="measure")
    history, rows = measure_timeline(root)
    rename = rows[-1].operation
    calls = []
    calculate = changes.run_survey

    def track_refit(*args, **kwargs):
        calls.append(True)
        return calculate(*args, **kwargs)

    monkeypatch.setattr(changes, "run_survey", track_refit)
    changed = change_measure_action(root, history.history_version, rename.identity, TimelineCommand.SUPPRESS,
                                    {"suppressed": True})

    assert calls == [True] and changed.record.is_current
    assert changed.objects.face("top").name == "Top"
    assert active.read_bytes() == current_bytes
    assert measured_face_rows(load_active_survey(root))


def test_new_verified_find_can_be_calculated_after_reselecting_legacy(saved_selection):
    root, _, _, solution, legacy_key = saved_selection
    _select_legacy(saved_selection)
    acquired = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    assert acquired.result_key != legacy_key and acquired.solution == solution
    run_survey(root)
    recorded = load_active_survey(root)
    assert recorded.is_current and measured_face_rows(recorded)


def test_timeline_labels_unavailable_find_geometry_without_crossing_out_the_operation(saved_selection):
    pytest.importorskip("PySide6")
    from cloudet.gui.measure.timeline_view import _row_items

    root, _, _, _, _ = saved_selection
    _select_legacy(saved_selection)
    _, (normal, legacy) = measure_timeline(root)
    assert normal.status is legacy.status is OperationStatus.APPLIED and not normal.geometry_unavailable
    item = _row_items(legacy)[1]
    assert item.text() == f"{legacy.label} · geometry unavailable"
    assert not item.font().strikeOut()
    assert _row_items(normal)[1].text() == normal.label
    suppressed = replace(legacy, status=OperationStatus.SUPPRESSED)
    assert _row_items(suppressed)[1].text() == f"{legacy.label} · Suppressed"
    build = replace(legacy, operation=replace(legacy.operation, kind="measure.build"), label="Build")
    assert _row_items(build)[1].text() == "Build"
    unavailable_build = replace(build, status=OperationStatus.UNAVAILABLE)
    item = _row_items(unavailable_build)[1]
    assert item.text() == "Build · ⚠ geometry unavailable · not applied" and item.font().strikeOut()

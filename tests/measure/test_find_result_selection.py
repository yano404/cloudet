"""Reselect verified Find results and protect saved records on refusal."""

from dataclasses import replace

import pytest

from cloudet.data.face_acquisition import cached_face_acquisition_path, face_acquisition_path, read_acquisition_index
from cloudet.data.files import FileVersion, track_publications
from cloudet.data.object_storage import objects_path
from cloudet.data.operations.find_history import find_result_key
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.project_updates import capture_project_edit
from cloudet.data.records import InvalidRecord
from cloudet.data.survey.assembly_rows import measured_face_rows
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import result_path
from cloudet.measure.find_faces import find_faces
from cloudet.measure.history import changes
from cloudet.measure.history.changes import TimelineCommand, change_measure_action
from cloudet.measure.history.rows import measure_timeline, preview_measure_action
from cloudet.measure.measure_export import export_measure, geometry_summary_path
from cloudet.measure.measure_records import load_active_survey, read_active_survey
from cloudet.measure.survey_workflow import run_survey
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.project_records import write_earlier_operations
from tests.support.survey_testbed import photogrammetry_search_project


@pytest.fixture
def saved_selection(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    photogrammetry_search_project(root)
    retained = find_faces(root, cancelled=lambda: False, progress=lambda *_: None, compute_backend="numpy")
    active = find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    run_survey(root)
    history = read_operation_history(root)
    previous, current = history.operations[-2:]
    assert find_result_key(previous) == retained.result_key != active.result_key == find_result_key(current)
    assert retained.scan_input_version == active.scan_input_version and active.scan_input_version
    assert retained.faces["top"].scans == active.faces["top"].scans == ("first", "second")
    return root, history, current, active.solution, retained.result_key


def select_retained(saved_selection, *, cancelled=None):
    root, history, current, _, _ = saved_selection
    return change_measure_action(root, history.history_version, current.identity, TimelineCommand.SUPPRESS,
                                 {"suppressed": True}, cancelled=cancelled)


def test_reselecting_recorded_find_can_refit_and_be_undone(saved_selection):
    root, _, current, solution, key = saved_selection
    active = face_acquisition_path(root, solution)
    retained = cached_face_acquisition_path(root, solution, key)
    result = result_path(root, solution)
    history = operation_history_path(root)
    paths = (active, result, history)
    before = tuple(path.read_bytes() for path in paths)
    assert load_active_survey(root).is_current
    with capture_project_edit(root) as edit:
        selected = select_retained(saved_selection)
    assert selected.record.is_current and measured_face_rows(selected.record)
    assert active.read_bytes() == retained.read_bytes()
    assert result in edit.changed_paths
    selected_bytes = tuple(path.read_bytes() for path in paths)
    shown, rows = measure_timeline(root)
    assert rows[-1].operation.identity == current.identity and rows[-1].status is OperationStatus.SUPPRESSED
    assert preview_measure_action(root, shown.history_version, current.identity).adjustment == solution

    edit.restore_records(undo=True)
    assert tuple(path.read_bytes() for path in paths) == before and load_active_survey(root).is_current
    edit.restore_records(undo=False)
    assert tuple(path.read_bytes() for path in paths) == selected_bytes and load_active_survey(root).is_current


@pytest.mark.parametrize("other_adjustment", [False, True], ids=["current", "suppressed-other"])
def test_incomplete_saved_find_history_refuses_selection_and_fit_without_replacement(saved_selection, other_adjustment):
    root, history, current, solution, key = saved_selection
    values = {field: value for field, value in current.values.items() if field not in ("scans", "scan_inputs")}
    if other_adjustment:
        values["adjustment"] = "other-adjustment"
    incomplete = replace(current, values=values, suppressed=other_adjustment)
    history = history.replacing(current.identity, incomplete)
    write_earlier_operations(root, history)
    paths = (operation_history_path(root), face_acquisition_path(root, solution), result_path(root, solution),
             objects_path(root), cached_face_acquisition_path(root, solution, key))
    before = {path: (path.read_bytes(), FileVersion.at_path(path)) for path in paths}
    writes = []
    output = root.parent / "geometry.json"
    with track_publications(lambda _source, destination: writes.append(destination)):
        with pytest.raises(InvalidRecord, match="does not record the source scans"):
            select_retained((root, history, incomplete, solution, key))
        with pytest.raises(InvalidRecord, match="does not record the source scans"):
            measure_timeline(root)
        state = read_active_survey(root)
        assert state.refit_block == "Operation history could not be read." and not state.record.is_current
        assert not measured_face_rows(state.record)
        for selection in ("", solution):
            with pytest.raises(InvalidMeasurement, match="measured inputs changed"):
                export_measure(root, output, solution=selection)
    assert not output.exists() and not geometry_summary_path(output).exists()
    assert not writes and before == {path: (path.read_bytes(), FileVersion.at_path(path)) for path in paths}
    assert read_acquisition_index(root, solution).acquisition.result_key == find_result_key(current)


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
                select_retained(saved_selection)
        elif fault == "failed selection publication":
            with pytest.raises(OSError, match="selected Find could not be published"):
                select_retained(saved_selection)
        else:
            assert select_retained(saved_selection, cancelled=lambda: bool(written)) is None
    assert written == ([] if fault == "missing cached result" else [active])
    assert before == {path: path.read_bytes() if path.is_file() else None for path in paths}
    assert load_active_survey(root).is_current


def test_manual_history_edit_refits_the_unchanged_verified_find_key(saved_selection, monkeypatch):
    root, _, _, solution, _ = saved_selection
    active = face_acquisition_path(root, solution)
    current_bytes = active.read_bytes()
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


def test_timeline_labels_current_find_suppression_and_unavailable_build(saved_selection):
    pytest.importorskip("PySide6")
    from cloudet.gui.measure.timeline_view import _row_items

    root, _, _, _, _ = saved_selection
    _, rows = measure_timeline(root)
    normal = rows[-1]
    assert _row_items(normal)[1].text() == normal.label
    select_retained(saved_selection)
    _, rows = measure_timeline(root)
    suppressed = rows[-1]
    assert suppressed.status is OperationStatus.SUPPRESSED
    assert _row_items(suppressed)[1].text() == f"{suppressed.label} · Suppressed"

    build = replace(normal, operation=replace(normal.operation, kind="measure.build"), label="Build",
                    status=OperationStatus.UNAVAILABLE, geometry_unavailable=True)
    item = _row_items(build)[1]
    assert item.text() == "Build · ⚠ geometry unavailable · not applied" and item.font().strikeOut()

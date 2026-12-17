"""Preserve a current Find selection across automatic Measure work."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from cloudet.data.face_acquisition import face_acquisition_path, read_acquisition_index
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.settings import load_settings, save_settings
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import result_path
from cloudet.measure import find_faces as find_module
from cloudet.measure import survey_workflow
from cloudet.measure.find_faces import find_faces
from cloudet.measure.measure_records import load_active_survey, read_active_survey
from cloudet.measure.survey_workflow import refit_after_edit, refit_stale_survey, refit_switched_survey
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.measure.test_find_result_selection import saved_selection, select_retained
from tests.support.project_records import write_earlier_operations
from tests.support.survey_testbed import fixed_adjustment


def write_incomplete_find(root, current):
    history = read_operation_history(root)
    values = {field: value for field, value in current.values.items() if field not in ("scans", "scan_inputs")}
    write_earlier_operations(root, history.replacing(current.identity, replace(current, values=values)))


def test_switch_rechecks_history_that_changed_after_the_initial_read(saved_selection, monkeypatch):
    root, _, current, solution, _ = saved_selection
    edit_objects(root, "rename face", "top", "Another name", workspace="measure")
    assert not load_active_survey(root).is_current and not read_active_survey(root).refit_block
    paths = (face_acquisition_path(root, solution), result_path(root, solution))
    before = tuple(path.read_bytes() for path in paths)
    load_objects = survey_workflow.load_objects

    def change_while_unlocked(project):
        objects = load_objects(project)
        write_incomplete_find(root, current)
        return objects

    monkeypatch.setattr(survey_workflow, "load_objects", change_while_unlocked)
    state = refit_switched_survey(root, solution, progress=lambda *_: pytest.fail("automatic acquisition"))

    assert state.refit_block == "Operation history could not be read." and not state.record.is_current
    assert tuple(path.read_bytes() for path in paths) == before


def test_inflight_automatic_find_does_not_overwrite_a_verified_selection(saved_selection, monkeypatch):
    root, _, current, solution, key = saved_selection
    settings = load_settings(root)
    save_settings(root, replace(settings, detection=replace(settings.detection, seed=settings.detection.seed + 2)))
    paths = (face_acquisition_path(root, solution), operation_history_path(root), result_path(root, solution))
    original = find_module._calculate_regions
    selected = []

    def select_during_search(*args, **kwargs):
        candidates = original(*args, **kwargs)
        assert candidates is not None
        selection = select_retained((root, read_operation_history(root), current, solution, key))
        assert selection.record.is_current
        selected.append(tuple(path.read_bytes() for path in paths))
        return candidates

    monkeypatch.setattr(find_module, "_calculate_regions", select_during_search)
    with pytest.raises(InvalidMeasurement, match="(operations|face_acquisition).json changed"):
        find_faces(root, cancelled=lambda: False, progress=lambda *_: None, solution=solution, reuse=True)

    assert selected == [tuple(path.read_bytes() for path in paths)]
    assert read_acquisition_index(root, solution).acquisition.result_key == key
    assert load_active_survey(root).is_current


def test_stale_request_for_previous_adjustment_does_not_refit_after_switch(saved_selection):
    root, _, _, solution, _ = saved_selection
    assert select_retained(saved_selection).record.is_current
    result = result_path(root, solution)
    before = result.read_bytes()
    fixed_adjustment(root, "another-adjustment")

    state = refit_stale_survey(root, solution)
    assert state.record is None and not state.refit_block
    assert not result_path(root, "another-adjustment").exists() and result.read_bytes() == before


def test_explicit_refit_keeps_a_verified_find_selection(saved_selection):
    root, _, _, solution, key = saved_selection
    assert select_retained(saved_selection).record.is_current
    active = face_acquisition_path(root, solution)
    before = active.read_bytes()
    edit_objects(root, "rename face", "top", "Another name", workspace="measure")
    assert not load_active_survey(root).is_current

    assert refit_after_edit(root).is_current
    assert active.read_bytes() == before and read_acquisition_index(root, solution).acquisition.result_key == key


def test_read_completion_shows_an_invalid_history_without_starting_recalculation(saved_selection):
    pytest.importorskip("PySide6")
    from cloudet.gui.measure.face_details import FaceDetails

    root, _, current, solution, _ = saved_selection
    write_incomplete_find(root, current)
    state = read_active_survey(root)
    assert state.record is not None and not state.record.is_current
    statuses, notices, displayed = [], [], []
    view = FaceDetails.__new__(FaceDetails)
    view._switch_from = "other"
    view.retained = object()
    view.show_record = displayed.append
    view._note_solution_change = notices.append
    view.window = SimpleNamespace(status=lambda msg, **_: statuses.append(msg))
    request = SimpleNamespace(selection=(root, solution, False, None, True))

    view._record_done(request, SimpleNamespace(result=state, error=None))

    assert displayed == [state.record] and view.retained is None and view._switch_from is None
    assert notices == [""] and statuses == ["Operation history could not be read."]

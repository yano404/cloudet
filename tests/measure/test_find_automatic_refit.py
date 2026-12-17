"""Check the shared automatic Measure decision on reopen and adjustment switch."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from cloudet.data.face_acquisition import face_acquisition_path, read_acquisition_index
from cloudet.data.operations.find_history import FIND_POINTS_UNRECORDED
from cloudet.data.operations.operation_history import OPERATION_HISTORY, operation_history_path, read_operation_history
from cloudet.data.records import write_record
from cloudet.data.settings import load_settings, save_settings
from cloudet.data.survey.paths import result_path
from cloudet.measure import find_faces as find_module
from cloudet.measure import survey_workflow
from cloudet.measure.find_faces import find_faces
from cloudet.measure.measure_records import load_active_survey, read_active_survey
from cloudet.measure.survey_workflow import refit_after_edit, refit_stale_survey, refit_switched_survey
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.measure.test_find_result_selection import _select_legacy, saved_selection
from tests.support.survey_testbed import fixed_adjustment


@pytest.mark.parametrize("other_input_changed", [False, True])
def test_reopen_and_switch_keep_the_result_saved_before_the_legacy_find_selection(saved_selection, other_input_changed):
    root, _, _, solution, _ = saved_selection
    result = result_path(root, solution)
    acquisition = face_acquisition_path(root, solution)
    previous_result = result.read_bytes()
    _select_legacy(saved_selection)
    if other_input_changed:
        edit_objects(root, "rename face", "top", "Another name", workspace="measure")
    before = (acquisition.read_bytes(), operation_history_path(root).read_bytes())

    state = read_active_survey(root)
    assert state.refit_block == FIND_POINTS_UNRECORDED and not state.record.is_current
    assert "face_acquisition.json" in state.record.outdated_inputs
    assert FIND_POINTS_UNRECORDED in state.record.outdated_inputs
    assert ("objects.json" in state.record.outdated_inputs) == other_input_changed
    events = []
    assert refit_stale_survey(root, solution) == state
    assert refit_switched_survey(root, solution, progress=lambda *event: events.append(event)) == state
    assert not events and result.read_bytes() == previous_result
    assert (acquisition.read_bytes(), operation_history_path(root).read_bytes()) == before


def test_switch_with_legacy_selection_and_no_saved_fit_does_not_find_or_measure(saved_selection):
    root, _, _, solution, legacy_key = saved_selection
    _select_legacy(saved_selection)
    result = result_path(root, solution)
    result.unlink()
    acquisition = face_acquisition_path(root, solution)
    before = acquisition.read_bytes(), operation_history_path(root).read_bytes()
    state = read_active_survey(root)
    assert state.record is None and state.refit_block == FIND_POINTS_UNRECORDED

    assert refit_switched_survey(root, solution) == state
    assert find_faces(root, cancelled=lambda: False, progress=lambda *_: pytest.fail("automatic acquisition"), reuse=True) is None
    assert not result.exists()
    assert (acquisition.read_bytes(), operation_history_path(root).read_bytes()) == before
    assert read_acquisition_index(root, solution).acquisition.result_key == legacy_key


def test_switch_before_find_rechecks_a_legacy_key_selected_after_the_initial_read(saved_selection, monkeypatch):
    root, _, legacy, solution, key = saved_selection
    edit_objects(root, "rename face", "top", "Another name", workspace="measure")
    assert not load_active_survey(root).is_current and not read_active_survey(root).refit_block
    result = result_path(root, solution)
    before = result.read_bytes()
    load_objects = survey_workflow.load_objects

    def select_while_unlocked(project):
        _select_legacy((root, read_operation_history(root), legacy, solution, key))
        return load_objects(project)

    monkeypatch.setattr(survey_workflow, "load_objects", select_while_unlocked)
    state = refit_switched_survey(root, solution, progress=lambda *_: pytest.fail("automatic acquisition"))

    assert state.refit_block == FIND_POINTS_UNRECORDED and not state.record.is_current
    assert result.read_bytes() == before and read_acquisition_index(root, solution).acquisition.result_key == key


def test_inflight_automatic_find_does_not_replace_a_legacy_key_selected_before_publication(saved_selection, monkeypatch):
    root, _, legacy, solution, key = saved_selection
    settings = load_settings(root)
    changed = replace(settings, detection=replace(settings.detection, seed=settings.detection.seed + 1))
    save_settings(root, changed)
    edit_objects(root, "rename face", "top", "Another name", workspace="measure")
    result = result_path(root, solution)
    before = result.read_bytes()
    original = find_module._calculate_regions
    events = []

    def select_during_search(*args, **kwargs):
        candidates = original(*args, **kwargs)
        assert candidates is not None
        _select_legacy((root, read_operation_history(root), legacy, solution, key))
        events.append(True)
        return candidates

    monkeypatch.setattr(find_module, "_calculate_regions", select_during_search)
    state = refit_switched_survey(root, solution)

    assert events == [True] and state.refit_block == FIND_POINTS_UNRECORDED and not state.record.is_current
    assert result.read_bytes() == before and read_acquisition_index(root, solution).acquisition.result_key == key


def test_stale_request_for_previous_adjustment_does_not_refit_after_switch(saved_selection):
    root, _, _, solution, _ = saved_selection
    _select_legacy(saved_selection)
    result = result_path(root, solution)
    before = result.read_bytes()
    fixed_adjustment(root, "another-adjustment")

    state = refit_stale_survey(root, solution)
    assert state.record is None and not state.refit_block
    assert not result_path(root, "another-adjustment").exists() and result.read_bytes() == before


def test_an_edited_legacy_row_does_not_replace_a_different_verified_key_on_switch(saved_selection):
    root, history, legacy, solution, old_key = saved_selection
    current = read_acquisition_index(root, solution).acquisition.result_key
    assert current != old_key
    older = replace(legacy, suppressed=False, values={**legacy.values, "limit_to_targets": True})
    revised = history.replacing(legacy.identity, older)
    write_record(operation_history_path(root), OPERATION_HISTORY, revised.record_values(), root=root)
    active = face_acquisition_path(root, solution)
    before = active.read_bytes()

    state = refit_switched_survey(root, solution)

    assert not state.refit_block and state.record.is_current
    assert read_acquisition_index(root, solution).acquisition.result_key == current and active.read_bytes() == before


def test_explicit_refit_does_not_take_the_automatic_refusal_branch(saved_selection, monkeypatch):
    root, _, _, solution, _ = saved_selection
    _select_legacy(saved_selection)
    before = face_acquisition_path(root, solution).read_bytes()
    calls = []
    run = survey_workflow.run_survey

    def track(*args, **kwargs):
        calls.append(True)
        return run(*args, **kwargs)

    monkeypatch.setattr(survey_workflow, "run_survey", track)
    assert not refit_after_edit(root).is_current
    assert calls == [True] and face_acquisition_path(root, solution).read_bytes() == before


@pytest.mark.parametrize("switch_from, read_only, existing", [(None, False, True), ("other", False, True), ("other", True, False)])
def test_read_completion_shows_the_refusal_without_starting_or_announcing_recalculation(
    saved_selection, switch_from, read_only, existing,
):
    pytest.importorskip("PySide6")
    from cloudet.gui.measure.face_details import FaceDetails

    root, _, _, solution, _ = saved_selection
    _select_legacy(saved_selection)
    if not existing:
        result_path(root, solution).unlink()
    state = read_active_survey(root)
    statuses, notices, displayed = [], [], []
    view = FaceDetails.__new__(FaceDetails)
    view._switch_from = switch_from
    view.retained = object()
    view.show_record = lambda record: displayed.append(record)
    view._note_solution_change = notices.append
    view.window = SimpleNamespace(files=SimpleNamespace(read_only=read_only), status=lambda msg, **_: statuses.append(msg))
    request = SimpleNamespace(selection=(root, solution, False, None))

    view._record_done(request, SimpleNamespace(result=state, error=None))

    assert displayed == [state.record] and view.retained is None and view._switch_from is None
    assert notices == [""] and len(statuses) == 1 and FIND_POINTS_UNRECORDED in statuses[0]
    assert ("Run Find again" in statuses[0]) != read_only
    assert "Recalculating …" not in statuses[0] and "Measuring" not in statuses[0]

"""Find index comparison validates only the result identified by the requested key."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from cloudet.data.face_acquisition import (
    CONFIRMED_ACQUISITION, FACE_ACQUISITION, cached_face_acquisition_path, confirmed_acquisition_path,
    face_acquisition_path, read_acquisition_index, save_face_acquisition,
)
from cloudet.data.files import track_publications
from cloudet.data.operations.operation_history import FIND_ACTION, operation_history_path, read_operation_history
from cloudet.data.records import InvalidRecord, read_record, write_record
from cloudet.data.survey.paths import result_path
from cloudet.measure.find_faces import find_faces
from cloudet.measure.history.changes import TimelineCommand, change_measure_action
from cloudet.measure.history.rows import preview_measure_action
from cloudet.measure.measure_records import read_active_survey
from cloudet.measure.survey_workflow import refit_stale_survey, run_survey
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.survey_testbed import photogrammetry_search_project


def _find(root, *, reuse=False, cancelled=lambda: False, progress=lambda *_: None):
    return find_faces(root, cancelled=cancelled, progress=progress, reuse=reuse)


def _stored_bytes(paths):
    return tuple(path.read_bytes() for path in paths)


@pytest.fixture
def damaged_active_index(tmp_path):
    root = tmp_path
    photogrammetry_search_project(root)
    first = _find(root)
    edit_objects(root, "new face", None, "Second face", workspace="measure")
    second = _find(root)
    assert second.result_key != first.result_key
    run_survey(root)
    history = read_operation_history(root)
    first_action, second_action = (row for row in history.operations if row.kind == FIND_ACTION)
    original_preview = preview_measure_action(root, history.history_version, first_action.identity)
    assert original_preview.record.face("top").sources
    active = face_acquisition_path(root, first.solution)
    first_path = cached_face_acquisition_path(root, first.solution, first.result_key)
    second_path = cached_face_acquisition_path(root, first.solution, second.result_key)
    first_confirmed = confirmed_acquisition_path(root, first.solution, first.result_key)
    second_confirmed = confirmed_acquisition_path(root, second.solution, second.result_key)
    paths = (active, first_path, second_path, operation_history_path(root), result_path(root, first.solution),
             first_confirmed, second_confirmed)
    damaged = read_record(second_confirmed, CONFIRMED_ACQUISITION)
    damaged["body"]["faces"] = []
    write_record(second_confirmed, CONFIRMED_ACQUISITION, damaged["body"], root=root, inputs=damaged["inputs"])
    return SimpleNamespace(root=root, first=first, second=second, paths=paths, history=history, active=active,
                           first_action=first_action, second_action=second_action, original_preview=original_preview)


def test_preview_of_another_key_keeps_confirmed_points_with_a_damaged_active_body(damaged_active_index):
    context = damaged_active_index
    root = context.root
    before = _stored_bytes(context.paths)

    preview = preview_measure_action(root, context.history.history_version, context.first_action.identity)
    assert preview.record.body == context.original_preview.record.body and not preview.limitation
    assert _stored_bytes(context.paths) == before
    state = read_active_survey(root)
    assert state.refit_block == "Saved Find results could not be read." and not state.record.is_current
    assert refit_stale_survey(root, context.first.solution) == state
    with pytest.raises(InvalidRecord, match="does not match its confirmed contents"):
        read_acquisition_index(root, context.first.solution)
    with pytest.raises(InvalidRecord, match="does not match its confirmed contents"):
        read_acquisition_index(root, context.first.solution, result_key=context.second.result_key)
    with pytest.raises(InvalidRecord, match="does not match its confirmed contents"):
        _find(root, reuse=True)
    assert _stored_bytes(context.paths) == before


@pytest.mark.parametrize("cancel", [False, True])
def test_explicit_history_reselection_can_replace_a_different_damaged_key(damaged_active_index, cancel):
    context = damaged_active_index
    before = _stored_bytes(context.paths)
    selection_written = []

    def track(_source, destination):
        if destination == context.active:
            selection_written.append(destination)

    with track_publications(track):
        result = change_measure_action(context.root, context.history.history_version, context.second_action.identity,
                                       TimelineCommand.SUPPRESS, {"suppressed": True},
                                       cancelled=lambda: cancel and bool(selection_written))

    assert selection_written
    if cancel:
        assert result is None and _stored_bytes(context.paths) == before
    else:
        selected = read_acquisition_index(context.root, context.first.solution).acquisition.result_key
        assert result.record.is_current and selected == context.first.result_key
        assert context.active.read_bytes() == before[1] and _stored_bytes(context.paths)[1:3] == before[1:3]


@pytest.mark.parametrize("cancel", [False, True])
def test_explicit_find_with_new_key_can_replace_a_different_damaged_key(damaged_active_index, cancel):
    context = damaged_active_index
    root = context.root
    edit_objects(root, "new face", None, "Third face", workspace="measure")
    before = _stored_bytes(context.paths)
    cancelled = False

    def stop_if_requested(done, total):
        nonlocal cancelled
        if cancel and done == total:
            cancelled = True

    found = _find(root, cancelled=lambda: cancelled, progress=stop_if_requested)

    if cancel:
        assert cancelled and found is None and _stored_bytes(context.paths) == before
    else:
        assert found.result_key not in (context.first.result_key, context.second.result_key)
        assert read_acquisition_index(root, context.first.solution).acquisition.result_key == found.result_key
        assert _stored_bytes(context.paths)[1:3] == before[1:3]


@pytest.mark.parametrize("bad_identity", ["unknown key", "invalid key", "wrong adjustment", "wrong retained key"])
def test_index_comparison_still_rejects_invalid_or_conflicting_identity(damaged_active_index, bad_identity):
    context = damaged_active_index
    root = context.root
    damaged_path = context.paths[1] if bad_identity == "wrong retained key" else context.active
    damaged = read_record(damaged_path, FACE_ACQUISITION)
    if bad_identity == "unknown key":
        damaged["body"]["result_key"] = None
    elif bad_identity == "invalid key":
        damaged["body"]["result_key"] = "invalid"
    elif bad_identity == "wrong adjustment":
        damaged["body"]["solution"] = "another-adjustment"
    else:
        damaged["body"]["result_key"] = context.second.result_key
    write_record(damaged_path, FACE_ACQUISITION, damaged["body"], root=root, inputs=damaged["inputs"])
    before = _stored_bytes(context.paths)

    with pytest.raises(InvalidRecord):
        read_acquisition_index(root, context.first.solution, result_key=context.first.result_key)
    proposed = context.first if bad_identity == "wrong retained key" else replace(context.first, result_key="f" * 64)
    with pytest.raises(InvalidRecord):
        save_face_acquisition(root, proposed)
    assert _stored_bytes(context.paths) == before

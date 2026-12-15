"""A migrated Find retains its saved acquisition and the historical selection."""

from dataclasses import replace

import pytest

from cloudet.data.face_acquisition import AcquiredFace, FaceAcquisition, prepare_acquisition_write, saved_acquired_face_count
from cloudet.data.object_faces import Source
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_records import object_catalogue_payload
from cloudet.data.operations.find_history import find_result_key, timeline_find_key
from cloudet.data.operations.operation_controls import EDIT_OPERATION, UNDO_OPERATION, effective_actions
from cloudet.data.operations.operation_history import (
    FIND_ACTION, PROJECT_SEED, OperationHistory, read_operation_history, save_operation_history,
)
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.scans import ScanSet, save_scans
from cloudet.measure.history.rows import measure_timeline
from cloudet.migrate.project_formats import MigrationError, migrate_project


ADJUSTMENT = "saved-adjustment"
PREVIOUS_KEY = "a" * 64


def _store_acquisition(project, key, targets):
    source = Source("mark", "sample", plane_id=1)
    faces = {face: AcquiredFace((source,)) for face in targets}
    prepared = prepare_acquisition_write(project, FaceAcquisition(ADJUSTMENT, faces, result_key=key), active=False)
    prepared.store(project, inputs=())


@pytest.fixture
def recorded_search(project_root):
    save_scans(project_root, ScanSet())
    seed = record_operation(PROJECT_SEED, values={
        "catalogue": object_catalogue_payload(Objects()), "acquisitions": {}, "recipe": {},
    })
    values = {"adjustment": ADJUSTMENT, "assignments": "from the catalogue"}
    initial = record_operation(FIND_ACTION, targets=("left", "right"), values=values)
    edited = replace(initial, targets=("left",))
    _store_acquisition(project_root, PREVIOUS_KEY, ())
    for search in (initial, edited):
        _store_acquisition(project_root, find_result_key(search), search.targets)
    recorded = replace(initial, values={**values, "outcome": {"previous_result_key": PREVIOUS_KEY, "found": 2}})
    edit = record_operation(EDIT_OPERATION, targets=(recorded.identity,), values={
        "targets": list(edited.targets),
        "values": {**values, "outcome": {"previous_result_key": PREVIOUS_KEY, "found": 1}},
    })
    return project_root, seed, recorded, edit, edited


def test_keeps_search_keys(recorded_search):
    project, seed, recorded, edit, edited = recorded_search
    path = save_operation_history(project, OperationHistory((seed, recorded, edit)), expected_version=None)
    original = path.read_bytes()
    assert str(path) in migrate_project(project, dry_run=True)
    assert path.read_bytes() == original

    migrate_project(project)

    history, rows = measure_timeline(project)
    assert [action.identity for action in history.operations if action.identity in {seed.identity, recorded.identity, edit.identity}] == [
        seed.identity, recorded.identity, edit.identity,
    ]
    search, = rows
    assert saved_acquired_face_count(project, ADJUSTMENT, find_result_key(search.operation)) == 1
    assert find_result_key(effective_actions(history)[recorded.identity]) == find_result_key(edited)
    assert all("outcome" not in action.values for action in history.operations)
    assert migrate_project(project) == []


def test_recalls_prior_acquisition(recorded_search):
    project, seed, recorded, _, _ = recorded_search
    save_operation_history(project, OperationHistory((seed, recorded)), expected_version=None)
    migrate_project(project)
    history = read_operation_history(project)
    earlier = history.timeline_prefix(recorded.identity, include_selected=False)
    assert timeline_find_key(earlier, ADJUSTMENT) is None

    undo = record_operation(UNDO_OPERATION, targets=(recorded.identity,))
    revised = OperationHistory((*history.operations, undo))

    assert timeline_find_key(revised, ADJUSTMENT) == PREVIOUS_KEY
    assert revised.latest_undo_candidate() is None


def test_refuses_unverifiable_count(recorded_search):
    project, seed, recorded, _, _ = recorded_search
    wrong = replace(recorded, values={**recorded.values, "outcome": {"previous_result_key": PREVIOUS_KEY, "found": 3}})
    path = save_operation_history(project, OperationHistory((seed, wrong)), expected_version=None)
    original = path.read_bytes()

    with pytest.raises(MigrationError, match="cannot verify its result count"):
        migrate_project(project)

    assert path.read_bytes() == original

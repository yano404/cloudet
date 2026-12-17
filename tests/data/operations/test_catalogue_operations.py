"""Verify replay against persistent object assignments and their attachments."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from tests.support.catalogue_changes import catalogue_changes
from tests.support.edit_testbed import recorded_edit

from cloudet.data import object_storage
from cloudet.data.object_faces import Face, Source
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_changes import catalogue_face_rows
from cloudet.data.operations.catalogue_operations import replay_catalogue_operations, retained_catalogue_regions
from cloudet.data.operations.catalogue_picks import record_measured_pick
from cloudet.data.operations.operation_history import (
    OPERATION_HISTORY, PROJECT_INPUT, PROJECT_SEED, OperationHistory, operation_history_path, read_operation_history,
)
from cloudet.data.operations.operation_replay import OperationStatus
from tests.support.project_records import save_operation_history
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.records import UnsupportedRecord, write_record
from cloudet.surfaces.catalogue_edits import edit_objects


@pytest.fixture
def saved_catalogue(tmp_path):
    project = tmp_path
    objects = Objects()
    face = objects.add_face(Face("stone", "Stone", sources=[Source("pick", "scan", region=np.arange(20))]))
    operation, regions = record_measured_pick(face, (), {"scan": 20}, None, created=True, replacing=False)
    object_storage.save_objects(project, objects, action=operation, additional_regions=regions)
    assert read_operation_history(project).operations[0].kind == PROJECT_SEED
    return project, face.id


def test_removed_region_remains_replayable(saved_catalogue):
    project, identity = saved_catalogue
    picked = read_operation_history(project).operations[-1].identity
    edit_objects(project, "delete face", identity)

    base = object_storage.objects_path(project).parent
    earlier = replay_catalogue_operations(read_operation_history(project).through(picked), base=base)
    restored = object_storage.objects_from_payload(earlier.state, base)

    assert np.array_equal(restored.face(identity).sources[0].region, np.arange(20))


def test_skips_edit_of_an_unmade_face(saved_catalogue):
    project, identity = saved_catalogue
    edit_objects(project, "rename face", identity, "Boundary")
    seed, picked, rename = read_operation_history(project).operations
    history = OperationHistory((seed, replace(picked, suppressed=True), rename))

    replay = replay_catalogue_operations(history)

    assert replay.outcomes[-1].status is OperationStatus.UNAVAILABLE


def test_rename_records_the_intended_name(saved_catalogue):
    project, identity = saved_catalogue
    before = object_storage.load_objects(project)
    edit_objects(project, "rename face", identity, "Boundary", workspace="measure")

    action = read_operation_history(project).operations[-1]
    assert (action.targets, action.values["name"]) == ((f"face:{identity}",), "Boundary")
    assert not {"objects", "faces", "edits"} & action.values.keys()
    assert object_storage.load_objects(project).edits == before.edits


def test_write_error_restores_history(saved_catalogue, monkeypatch):
    project, identity = saved_catalogue
    history = read_operation_history(project)
    path = object_storage.objects_path(project)
    before = path.read_bytes()

    def interrupted(*_args, **_kwargs):
        raise OSError("simulated storage error")

    monkeypatch.setattr(object_storage, "store_payload", interrupted)
    with pytest.raises(OSError, match="simulated storage error"):
        edit_objects(project, "rename face", identity, "Boundary")

    assert read_operation_history(project) == history
    assert path.read_bytes() == before


def test_refuses_unrecorded_rename(saved_catalogue):
    project, identity = saved_catalogue
    objects = object_storage.load_objects(project)
    objects.rename_face(identity, "Boundary")
    path = object_storage.save_objects(project, objects)
    original = path.read_bytes()
    history = read_operation_history(project)

    with pytest.raises(ValueError, match="changes outside the saved actions"):
        edit_objects(project, "assume face error", identity, 0.2)

    assert path.read_bytes() == original
    assert read_operation_history(project) == history


def test_loads_without_the_projection(saved_catalogue):
    project, identity = saved_catalogue
    object_storage.objects_path(project).unlink()

    loaded = object_storage.load_objects(project)

    assert loaded.face(identity).sources[0].point_count == 20


def test_undo_restores_removed_region(saved_catalogue):
    project, identity = saved_catalogue
    _, edit = recorded_edit(project, edit_objects, "delete face", identity)

    edit.restore_records(undo=True)

    restored = object_storage.load_objects(project).face(identity)
    np.testing.assert_array_equal(restored.sources[0].region, np.arange(20))


@pytest.mark.parametrize("command", ["pick", "replace pick", "delete face", "rename face"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("suppressed", [False, True])
def test_catalogue_commands_refuse_face_differences_before_publication(saved_catalogue, command, mixed, suppressed):
    project, identity = saved_catalogue
    if command == "rename face":
        edit_objects(project, command, identity, "Boundary")
    elif command == "delete face":
        edit_objects(project, command, identity)
    elif command == "replace pick":
        objects = object_storage.load_objects(project)
        face = objects.face(identity)
        previous = tuple(face.sources)
        face.sources = [Source("pick", "scan", region=np.arange(10, 30))]
        picked, regions = record_measured_pick(face, previous, {"scan": 20}, None, created=False, replacing=True)
        object_storage.save_objects(project, objects, action=picked, additional_regions=regions)
    history = read_operation_history(project)
    action = history.operations[-1]
    path, operations = object_storage.objects_path(project), operation_history_path(project)
    base = path.parent
    before = object_storage.object_catalogue_payload(Objects(unassigned=[Face("other", "Other")]))
    after = deepcopy(before)
    catalogue_face_rows(after)["other"]["face"]["name"] = "Name from the difference"
    difference = catalogue_changes(before, after)
    values = {**action.values, **difference} if mixed else difference
    malformed = history.replacing(action.identity, replace(action, values=values, suppressed=suppressed))
    existing = path.read_bytes(), operations.read_bytes()
    reason = "catalogue command cannot contain a catalogue face difference"

    with pytest.raises(UnsupportedRecord, match=reason):
        save_operation_history(project, malformed, expected_version=history.history_version)
    with pytest.raises(UnsupportedRecord, match=reason):
        replay_catalogue_operations(malformed, base=base)
    assert (path.read_bytes(), operations.read_bytes()) == existing

    write_record(operations, OPERATION_HISTORY, malformed.record_values(), root=project)
    malformed_bytes = operations.read_bytes()
    with pytest.raises(UnsupportedRecord, match=reason):
        read_operation_history(project)
    with pytest.raises(UnsupportedRecord, match=reason):
        object_storage.load_objects(project)
    assert (path.read_bytes(), operations.read_bytes()) == (existing[0], malformed_bytes)


def test_unknown_catalogue_operation_cannot_apply_a_difference():
    before = object_storage.object_catalogue_payload(Objects(unassigned=[Face("front", "Front")]))
    seed = record_operation(PROJECT_SEED, values={"catalogue": before})
    unfamiliar = record_operation("catalogue.unfamiliar", targets=("face:front",), values={"name": "Different"})
    replayed = replay_catalogue_operations(OperationHistory((seed, unfamiliar)))
    assert replayed.state == before
    assert replayed.outcomes[-1].status is OperationStatus.UNAVAILABLE
    assert "Unrecognized catalogue command" in replayed.outcomes[-1].reason


def test_catalogue_input_difference_keeps_its_historical_pick(tmp_path):
    points = np.arange(20)
    objects = Objects(unassigned=[Face("stone", "Stone", sources=[Source("pick", "scan", region=points)])])
    path = object_storage.save_objects(tmp_path, objects)
    before = object_storage.object_catalogue_payload(Objects())
    after = object_storage.object_catalogue_payload(objects)
    seed = record_operation(PROJECT_SEED, values={"catalogue": before, "catalogue_saved": False})
    added = record_operation(PROJECT_INPUT, values={"catalogue_changes": catalogue_changes(before, after)})
    save_operation_history(tmp_path, OperationHistory((seed, added)), expected_version=None)
    edit_objects(tmp_path, "delete face", "stone")
    current = read_operation_history(tmp_path)
    assert len(retained_catalogue_regions(current)) == 1
    assert not object_storage.load_objects(tmp_path).unassigned

    base = path.parent
    earlier = replay_catalogue_operations(current.through(added.identity), base=base)
    restored = object_storage.objects_from_payload(earlier.state, base)
    np.testing.assert_array_equal(restored.face("stone").picks()[0].region, points)


def test_string_action_cannot_publish_an_authored_catalogue(saved_catalogue):
    project, identity = saved_catalogue
    objects = object_storage.load_objects(project)
    objects.rename_face(identity, "Different")
    paths = object_storage.objects_path(project), operation_history_path(project)
    before = tuple(path.read_bytes() for path in paths)
    with pytest.raises(TypeError, match="requires a recorded operation"):
        object_storage.save_objects(project, objects, action="rename_face")
    assert tuple(path.read_bytes() for path in paths) == before

"""Verify replay against persistent object assignments and their attachments."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.data import object_storage
from cloudet.data.object_faces import Face, Source
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import replay_catalogue_operations
from cloudet.data.operations.operation_history import PROJECT_SEED, OperationHistory, read_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.surfaces.catalogue_edits import edit_objects


@pytest.fixture
def saved_catalogue(tmp_path):
    project = tmp_path
    objects = Objects()
    face = objects.add_face(Face("stone", "Stone", sources=[Source("pick", "scan", region=np.arange(20))]))
    object_storage.save_objects(project, objects, action="pick")
    assert read_operation_history(project).operations[0].kind == PROJECT_SEED
    return project, face.id


def test_removed_region_remains_replayable(saved_catalogue):
    project, identity = saved_catalogue
    picked = read_operation_history(project).operations[-1].identity
    objects = object_storage.load_objects(project)
    objects.delete_face(identity)
    object_storage.save_objects(project, objects, action="delete_face")

    earlier = replay_catalogue_operations(read_operation_history(project).through(picked))
    restored = object_storage.objects_from_payload(earlier.state, object_storage.objects_path(project).parent)

    assert np.array_equal(restored.face(identity).sources[0].region, np.arange(20))


def test_skips_edit_of_an_unmade_face(saved_catalogue):
    project, identity = saved_catalogue
    objects = object_storage.load_objects(project)
    objects.rename_face(identity, "Boundary")
    object_storage.save_objects(project, objects, action="rename_face")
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
    objects = object_storage.load_objects(project)
    objects.rename_face(identity, "Boundary")

    def interrupted(*_args, **_kwargs):
        raise OSError("simulated storage error")

    monkeypatch.setattr(object_storage, "store_payload", interrupted)
    with pytest.raises(OSError, match="simulated storage error"):
        object_storage.save_objects(project, objects, action="rename_face")

    assert read_operation_history(project) == history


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


def test_undo_keeps_published_prefix(saved_catalogue):
    project, _ = saved_catalogue
    before = read_operation_history(project)
    picked = before.operations[-1].identity

    object_storage.undo_catalogue_action(project, picked)

    assert not object_storage.load_objects(project).faces()
    history = read_operation_history(project)
    assert history.through(picked).history_version == before.history_version
    assert replay_catalogue_operations(history).outcomes[-2].status is OperationStatus.UNDONE


def test_undo_restores_removed_region(saved_catalogue):
    project, identity = saved_catalogue
    objects = object_storage.load_objects(project)
    objects.delete_face(identity)
    object_storage.save_objects(project, objects, action="delete_face")
    deleted = read_operation_history(project).operations[-1].identity

    object_storage.undo_catalogue_action(project, deleted)

    restored = object_storage.load_objects(project).face(identity)
    np.testing.assert_array_equal(restored.sources[0].region, np.arange(20))

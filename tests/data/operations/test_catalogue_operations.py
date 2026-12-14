"""Verify replay against persistent object assignments and their attachments."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.data import object_storage
from cloudet.data.object_faces import Face, Source
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import replay_catalogue_operations
from cloudet.data.operations.operation_history import OperationHistory, read_operation_history
from cloudet.data.operations.operation_replay import OperationStatus


@pytest.fixture
def saved_catalogue(tmp_path):
    project = tmp_path
    objects = Objects()
    face = objects.add_face(Face("stone", "Stone", sources=[Source("pick", "scan", region=np.arange(20))]))
    object_storage.save_objects(project, objects, action="pick")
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


def test_carries_interleaved_edits(saved_catalogue):
    project, identity = saved_catalogue
    objects = object_storage.load_objects(project)
    objects.rename_face(identity, "Boundary")
    object_storage.save_objects(project, objects)
    objects.face(identity).assumed_error_mm = 0.2
    object_storage.save_objects(project, objects, action="assume_face_error")

    replayed = replay_catalogue_operations(read_operation_history(project))
    face, = replayed.state["unassigned"]

    assert face["name"] == "Boundary"


def test_loads_without_the_projection(saved_catalogue):
    project, identity = saved_catalogue
    object_storage.objects_path(project).unlink()

    loaded = object_storage.load_objects(project)

    assert loaded.face(identity).sources[0].point_count == 20

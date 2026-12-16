"""Publish catalogue projections only for the version previously read."""

import numpy as np
import pytest

from cloudet.data.formats import OBJECTS
from cloudet.data.object_faces import Face, Source
from cloudet.data.object_storage import (
    load_objects, object_catalogue_payload, objects_path, save_objects, store_catalogue_projection,
)
from cloudet.data.objects import Objects
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.project_updates import capture_project_edit
from cloudet.data.records import edit_entry, read_record, write_record
from cloudet.measure.history.changes import TimelineCommand, change_measure_action
from cloudet.surfaces.catalogue_edits import edit_objects


def test_first_projection_has_no_preceding_version(tmp_path):
    assert load_objects(tmp_path) is None
    regions = {}
    objects = Objects(unassigned=[Face("front", "Front", sources=[Source("pick", "scan", region=np.arange(3))])])
    document = object_catalogue_payload(objects, regions)

    store_catalogue_projection(tmp_path, document, expected_version=None, inputs=(), regions=regions)

    restored = load_objects(tmp_path)
    assert restored.saved_version is not None
    np.testing.assert_array_equal(restored.face("front").picks()[0].region, np.arange(3))


def test_stale_projection_keeps_later_catalogue_history_and_picks(tmp_path):
    objects = Objects(unassigned=[Face("front", "Front", sources=[Source("pick", "scan", region=np.arange(3))])])
    path = save_objects(tmp_path, objects)
    edit_objects(tmp_path, "rename face", "front", "Boundary", workspace="measure")
    loaded = load_objects(tmp_path)
    body = read_record(path, OBJECTS)["body"]
    obsolete = edit_entry("split face", "other", {"original": {"face": body["unassigned"][0]}}, {})
    write_record(path, OBJECTS, {**body, "edits": [obsolete]}, root=tmp_path, backup_previous=True)
    files = {file: file.read_bytes() for file in path.parent.rglob("*") if file.is_file()}
    history = operation_history_path(tmp_path).read_bytes()
    regions = {}
    replacement = Objects(unassigned=[Face("other", "Other", sources=[Source("pick", "scan", region=np.arange(3, 6))])])
    document = object_catalogue_payload(replacement, regions)

    with pytest.raises(ValueError, match="object list changed"):
        store_catalogue_projection(tmp_path, document, expected_version=loaded.saved_version, inputs=(), regions=regions)

    assert {file: file.read_bytes() for file in path.parent.rglob("*") if file.is_file()} == files
    assert operation_history_path(tmp_path).read_bytes() == history


def test_timeline_recreates_missing_projection_and_undo_restores_its_absence(tmp_path):
    objects = Objects(unassigned=[Face("front", "Front", sources=[Source("pick", "scan", region=np.arange(3))])])
    path = save_objects(tmp_path, objects)
    edit_objects(tmp_path, "rename face", "front", "Boundary", workspace="measure")
    path.rename(tmp_path / "original-catalogue.json")
    operations = operation_history_path(tmp_path)
    history, before = read_operation_history(tmp_path), operations.read_bytes()
    action = history.operations[-1]
    restored = load_objects(tmp_path)
    assert restored.saved_version is None and restored.face("front").name == "Boundary"

    with capture_project_edit(tmp_path) as captured:
        change_measure_action(tmp_path, history.history_version, action.identity, TimelineCommand.SUPPRESS, {"suppressed": True})

    assert objects_path(tmp_path).is_file()
    current = load_objects(tmp_path)
    assert current.face("front").name == "Front"
    np.testing.assert_array_equal(current.face("front").picks()[0].region, np.arange(3))
    captured.restore_records(undo=True)
    assert not path.exists() and operations.read_bytes() == before
    assert load_objects(tmp_path).face("front").name == "Boundary"

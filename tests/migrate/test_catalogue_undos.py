"""Preserve a saved catalogue Undo when it can become a replay control."""

from copy import deepcopy
from dataclasses import replace

import pytest

from cloudet.data.formats import OBJECTS, store_payload
from cloudet.data.object_storage import load_objects, undo_catalogue_action
from cloudet.data.operations.catalogue_changes import catalogue_changes
from cloudet.data.operations.catalogue_operations import record_catalogue_command, replay_catalogue_operations
from cloudet.data.operations.catalogue_records import object_catalogue_payload, objects_path
from cloudet.data.operations.operation_controls import UNDO_OPERATION
from cloudet.data.operations.operation_history import (
    CATALOGUE_UNDO_RECORD, PROJECT_SEED, OperationHistory, read_operation_history, save_operation_history,
)
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.records import record_input
from cloudet.migrate.project_formats import MigrationError, migrate_project
from tests.support.survey_testbed import opposing_faces_project


@pytest.fixture
def renamed_faces(project_root):
    opposing_faces_project(project_root)
    objects = load_objects(project_root)
    initial = record_operation(PROJECT_SEED, values={"catalogue": object_catalogue_payload(objects), "recipe": {}})
    first = record_catalogue_command(objects, "rename face", "left", "Edited left")
    second = record_catalogue_command(objects, "rename face", "right", "Edited right")
    base = objects_path(project_root).parent
    one_rename = replay_catalogue_operations(OperationHistory((initial, first)), base=base).state
    two_renames = replay_catalogue_operations(OperationHistory((initial, first, second)), base=base).state
    undo = record_operation(CATALOGUE_UNDO_RECORD, targets=("face:right",), values=catalogue_changes(two_renames, one_rename))
    return project_root, (initial, first, second, undo), one_rename


def save_recorded_faces(root, actions, catalogue):
    """Store the catalogue snapshot with its operation receipt."""
    history = OperationHistory(actions)
    path = save_operation_history(root, history, expected_version=None)
    receipt = {**record_input("operations", path.name, path.read_bytes()), "operation": actions[-1].identity,
               "history_version": history.history_version}
    store_payload(objects_path(root), OBJECTS, catalogue, root=root, inputs=(receipt,))
    return path


def test_preserves_the_saved_state(renamed_faces):
    root, actions, catalogue = renamed_faces
    path = save_recorded_faces(root, actions, catalogue)
    original = path.read_bytes()

    assert str(path) in migrate_project(root, dry_run=True)
    assert path.read_bytes() == original
    migrate_project(root)

    history = read_operation_history(root)
    assert [(action.identity, action.created) for action in history.operations] == [
        (action.identity, action.created) for action in actions
    ]
    assert object_catalogue_payload(load_objects(root)) == catalogue
    converted = history.operations[-1]
    assert converted.kind == UNDO_OPERATION and converted.targets == (actions[-2].identity,)
    assert migrate_project(root) == []


def test_offers_the_remaining_rename(renamed_faces):
    root, actions, catalogue = renamed_faces
    save_recorded_faces(root, actions, catalogue)
    migrate_project(root)

    next_action = read_operation_history(root).latest_undo_candidate()
    assert next_action.identity == actions[1].identity
    undo_catalogue_action(root, next_action.identity)
    assert load_objects(root).face("left").name == "Left"


def test_refuses_an_unmatched_delta(renamed_faces):
    root, actions, catalogue = renamed_faces
    change = deepcopy(actions[-1].values)
    change["faces"]["after"]["right"]["face"]["name"] = "Another right"
    path = save_recorded_faces(root, (*actions[:-1], replace(actions[-1], values=change)), catalogue)
    original = path.read_bytes()

    with pytest.raises(MigrationError, match="no matching earlier action"):
        migrate_project(root)

    assert path.read_bytes() == original

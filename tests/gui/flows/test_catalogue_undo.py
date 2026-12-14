"""Undo a catalogue edit without reverting another face."""

import pytest

from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, save_objects, undo_catalogue_action
from cloudet.data.objects import Objects
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.surfaces.catalogue_edits import edit_objects


@pytest.fixture
def renamed(tmp_path):
    save_objects(tmp_path, Objects(unassigned=[Face("top", "Top"), Face("side", "Side")]))
    project = tmp_path
    edit_objects(project, "rename face", "top", "Lid")
    return project, read_operation_history(project).operations[-1].identity


def test_restores_one_face_only(renamed):
    """Restores one face while keeping the next edit."""
    root, action = renamed
    edit_objects(root, "rename face", "side", "Other side")

    restored = undo_catalogue_action(root, action)

    assert restored.face("top").name == "Top"
    assert restored.face("side").name == "Other side"


def test_refuses_edits_outside_history(renamed):
    """Refuse to overwrite an edit made outside the saved actions."""
    root, action = renamed
    catalogue = load_objects(root)
    catalogue.rename_face("top", "Top plate")
    saved = save_objects(root, catalogue)
    original = saved.read_bytes()

    with pytest.raises(ValueError, match="changes outside the saved actions"):
        undo_catalogue_action(root, action)

    assert saved.read_bytes() == original

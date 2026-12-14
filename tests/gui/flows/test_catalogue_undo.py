"""Undo a catalogue edit without reverting another face."""

import pytest

from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.objects import Objects
from cloudet.surfaces.catalogue_edits import edit_objects
from cloudet.data.object_undo import latest_catalogue_undo


@pytest.fixture
def renamed(tmp_path):
    save_objects(tmp_path, Objects(unassigned=[Face("top", "Top"), Face("side", "Side")]))
    project = tmp_path
    edit_objects(project, "rename face", "top", "Lid", authored=True)
    return project, latest_catalogue_undo(project)


def test_restores_one_face_only(renamed):
    """Restores one face while keeping the next edit."""
    root, undo = renamed
    edit_objects(root, "rename face", "side", "Other side", authored=True)

    restored = undo(root)

    assert restored.face("top").name == "Top"
    assert restored.face("side").name == "Other side"


def test_refuses_edits_outside_history(renamed):
    """Refuse to overwrite an edit made outside the saved actions."""
    root, undo = renamed
    edit_objects(root, "rename face", "top", "Top plate")

    with pytest.raises(ValueError, match="changes outside the saved actions"):
        undo(root)

    assert load_objects(root).face("top").name == "Top plate"

"""Undo a catalogue edit without reverting another face."""

from functools import partial

import pytest

from cloudet.data.face_decisions import FaceExclusion
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.objects import Objects
from cloudet.register.object_edits import edit_objects
from cloudet.register.object_undo import reversible_object_edit


@pytest.fixture
def renamed(tmp_path):
    save_objects(tmp_path, Objects(unassigned=[Face("top", "Top"), Face("side", "Side")]))
    _, undo = reversible_object_edit(tmp_path, partial(edit_objects, tmp_path, "rename face", "top", "Lid"))
    return tmp_path, undo


def test_restores_one_face_only(renamed):
    """Restores one face while keeping the next edit."""
    root, undo = renamed
    objects = load_objects(root)
    objects.face("side").decisions.excluded_scans["scan"] = FaceExclusion("separate surface")
    save_objects(root, objects)

    restored = undo(root)

    assert restored.face("top").name == "Top"
    assert restored.face("side").decisions.excluded_scans == {"scan": FaceExclusion("separate surface")}


def test_refuses_to_undo_later_edits(renamed):
    """Refuses to restore a face that was edited again."""
    root, undo = renamed
    edit_objects(root, "rename face", "top", "Top plate")

    with pytest.raises(ValueError, match="Face top changed"):
        undo(root)

    assert load_objects(root).face("top").name == "Top plate"

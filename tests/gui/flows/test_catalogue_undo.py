"""Restore the catalogue changes published by a window command."""

import pytest

from cloudet.data.files import InterruptedProjectUpdate
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.objects import Objects
from cloudet.data.project_updates import capture_project_edit
from cloudet.surfaces.catalogue_edits import edit_objects


@pytest.fixture
def renamed(tmp_path):
    save_objects(tmp_path, Objects(unassigned=[Face("top", "Top"), Face("side", "Side")]))
    with capture_project_edit(tmp_path) as edit:
        edit_objects(tmp_path, "rename face", "top", "Lid")
    return tmp_path, edit


def test_restores_previous_face_name(renamed):
    root, edit = renamed

    edit.restore_records(undo=True)

    assert load_objects(root).face("top").name == "Top"


def test_refuses_an_external_face_rename(renamed):
    root, edit = renamed
    catalogue = load_objects(root)
    catalogue.rename_face("side", "Other side")
    saved = save_objects(root, catalogue)
    original = saved.read_bytes()

    with pytest.raises(InterruptedProjectUpdate, match="objects.json changed"):
        edit.restore_records(undo=True)

    assert saved.read_bytes() == original

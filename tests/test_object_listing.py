"""A browser can read Pick descriptions before fetching their vertex indices."""

import numpy as np
import pytest

from cloudet.data.object_face_records import source_to_record
from cloudet.data.object_faces import Face, Source
from cloudet.data.object_storage import load_object_listing, load_objects, objects_version, save_objects
from cloudet.data.objects import Objects
from cloudet.register.object_edits import edit_objects
from cloudet.register.object_source_edits import move_scan_sources


@pytest.fixture
def object_project(tmp_path):
    first = Face("first", "First", sources=[Source("pick", "scan", region=np.arange(8, dtype=np.int64))])
    second = Face("second", "Second")
    save_objects(tmp_path, Objects(unassigned=[first, second]))
    return tmp_path


def test_listing_displays_the_count_without_loading_the_pick(object_project, monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail("the object listing opened a Pick array")

    monkeypatch.setattr(np, "load", refuse)
    first, = load_object_listing(object_project).face("first").sources

    assert first.label() == "scan: P (8 points)"


def test_moving_a_listed_pick_checks_its_current_identity(object_project):
    before = load_object_listing(object_project)
    expected = tuple(map(source_to_record, before.face("first").sources))
    current = load_objects(object_project)
    current.face("first").sources = [Source("pick", "scan", region=np.arange(2, 10, dtype=np.int64))]
    save_objects(object_project, current)

    with pytest.raises(ValueError, match="The selected sources changed"):
        move_scan_sources(object_project, "first", "second", expected=expected)


def test_moving_a_listed_pick_resolves_its_points(object_project):
    before = load_object_listing(object_project)
    expected = tuple(map(source_to_record, before.face("first").sources))
    move_scan_sources(object_project, "first", "second", expected=expected)

    moved, = load_objects(object_project).face("second").sources
    np.testing.assert_array_equal(moved.region, np.arange(8))


def test_move_requires_the_current_photo_points_to_belong_to_the_source(tmp_path):
    objects = Objects(unassigned=[Face("source", "Source", photo=("P1",)),
                                 Face("other", "Other", photo=("P2",)), Face("target", "Target")])
    save_objects(tmp_path, objects)

    with pytest.raises(ValueError, match="photogrammetry points have moved"):
        edit_objects(tmp_path, "move photo", ("P1", "P2"), "target", from_face="source")

    assert load_objects(tmp_path).face("target").photo == ()


def test_edit_refuses_the_version_from_an_old_listing(object_project):
    version = objects_version(object_project)
    edit_objects(object_project, "rename face", "first", "Current")

    with pytest.raises(ValueError, match="object list changed"):
        edit_objects(object_project, "rename face", "first", "Outdated", expected_version=version)

    assert load_objects(object_project).face("first").name == "Current"

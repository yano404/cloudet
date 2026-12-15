"""A browser can read Pick descriptions before fetching their vertex indices."""

import numpy as np
import pytest

from cloudet.data.object_face_records import source_to_record
from cloudet.data.object_faces import Face, Obj, Source
from cloudet.data.object_storage import load_object_listing, load_objects, objects_version, save_objects
from cloudet.data.objects import Objects, catalogue_face_title
from cloudet.data.operations.catalogue_records import object_catalogue_payload, objects_from_payload, objects_path
from cloudet.surfaces.catalogue_edits import edit_objects
from cloudet.data.object_source_edits import move_scan_sources


@pytest.fixture
def object_project(tmp_path):
    first = Face("first", "First", sources=[Source("pick", "scan", region=np.arange(8, dtype=np.int64))])
    second = Face("second", "Second")
    save_objects(tmp_path, Objects(unassigned=[first, second]))
    return tmp_path


@pytest.mark.parametrize(("face_id", "expected"), (("left", "Fixture › Left"), ("other", "Left")))
def test_face_title_reflects_owner(face_id, expected):
    catalogue = Objects(
        objects=[Obj("fixture", "Fixture", faces=[Face("left", "Left")])],
        unassigned=[Face("other", "Left")],
    )

    assert catalogue_face_title(catalogue, face_id) == expected


def test_count_does_not_load_pick(object_project, monkeypatch):
    """Listing displays the count without loading the pick."""
    def refuse(*args, **kwargs):
        pytest.fail("the object listing opened a Pick array")

    monkeypatch.setattr(np, "load", refuse)
    first, = load_object_listing(object_project).face("first").sources

    assert first.label() == "scan: P (8 points)"


def test_projection_can_hold_unsaved_rows(object_project):
    objects = load_object_listing(object_project)
    indices = np.arange(5, 10, dtype=np.int64)
    objects.face("second").append_scan_source(Source("pick", "scan", region=indices))
    regions = {}

    document = object_catalogue_payload(objects, regions, preserve_attachments=True)

    base = objects_path(object_project).parent
    source, = objects_from_payload(document, base, regions=regions).face("second").sources
    np.testing.assert_array_equal(source.region, indices)


def test_move_checks_current_pick_identity(object_project):
    """Moving a listed pick checks its current identity."""
    before = load_object_listing(object_project)
    expected = tuple(map(source_to_record, before.face("first").sources))
    current = load_objects(object_project)
    current.face("first").sources = [Source("pick", "scan", region=np.arange(2, 10, dtype=np.int64))]
    save_objects(object_project, current)

    with pytest.raises(ValueError, match="The selected sources changed"):
        move_scan_sources(object_project, "first", "second", expected=expected)


def test_move_resolves_listed_pick_vertices(object_project):
    """Moving a listed pick resolves its points."""
    before = load_object_listing(object_project)
    expected = tuple(map(source_to_record, before.face("first").sources))
    move_scan_sources(object_project, "first", "second", expected=expected)

    moved, = load_objects(object_project).face("second").sources
    np.testing.assert_array_equal(moved.region, np.arange(8))


def test_move_requires_current_photo_owner(tmp_path):
    """Move requires the current photo points to belong to the source."""
    objects = Objects(unassigned=[Face("source", "Source", photo=("P1",)),
                                 Face("other", "Other", photo=("P2",)), Face("target", "Target")])
    save_objects(tmp_path, objects)

    with pytest.raises(ValueError, match="photogrammetry points have moved"):
        edit_objects(tmp_path, "move photo", ("P1", "P2"), "target", from_face="source")

    assert load_objects(tmp_path).face("target").photo == ()


def test_edit_refuses_stale_listing(object_project):
    """Edit refuses the version from an old listing."""
    version = objects_version(object_project)
    edit_objects(object_project, "rename face", "first", "Current")

    with pytest.raises(ValueError, match="object list changed"):
        edit_objects(object_project, "rename face", "first", "Outdated", expected_version=version)

    assert load_objects(object_project).face("first").name == "Current"

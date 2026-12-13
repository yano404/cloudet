"""Keep the ownership of a sticker when a new face is connected."""

import pytest

from cloudet.data.object_faces import Face, Obj, Source
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.register.assign import MarkPlane
from cloudet.register.face_links import FaceLinks


@pytest.fixture
def assignments():
    target = Face("target", "Target")
    other = Face("other", "Other", photo=("Keep",), sources=[Source("mark", "second", 1)])
    objects = Objects([Obj("frame", "Frame", faces=[target, other])])
    marks = (MarkPlane("first", 0, "Front", markers=("S1", "S2", "S3"), photo=("Add", "Keep")),
             MarkPlane("second", 1, "Back", markers=("S3",)))
    links = FaceLinks(marks, {"S1": "Add", "S2": "Keep"}, frozenset({"Add", "Keep"}))
    return objects, links


def test_link_adds_only_unclaimed_points(assignments):
    objects, links = assignments
    notices = []

    links.attach(objects, ("first", 0), "target", notices)

    assert objects.face("target").photo == ("Add",)
    assert objects.face("other").photo == ("Keep",)
    assert notices == ["S2 kept on Frame › Other.", "S3 kept on Frame › Other."]


def test_link_logs_manual_and_automatic_choices_separately(assignments):
    objects, links = assignments

    links.attach(objects, ("first", 0), "target", [])

    manual, automatic = objects.edits
    assert manual["by"] == "hand"
    assert automatic["op"] == "assign photogrammetry from Mark plane"
    assert automatic["mark"] == ["first", 0]


def test_link_records_the_stickers_held_on_another_face(tmp_path, assignments):
    objects, links = assignments
    links.attach(objects, ("first", 0), "target", [])
    save_objects(tmp_path, objects)

    source, = load_objects(tmp_path).face("target").sources
    assert source.excluded_stickers == ("S2", "S3")


def test_photo_assignment_does_not_move_a_plane_held_by_another_face(assignments):
    objects, links = assignments
    notices = []

    links.attach_for_photos(objects, ("Add",), "target", notices)

    assert not objects.face("target").sources
    assert "S2 kept on Frame › Other." in notices

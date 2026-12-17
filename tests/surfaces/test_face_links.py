"""Keep the ownership of a sticker when a new face is connected."""

import numpy as np
import pytest

from cloudet.data.layout import scan_dir
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.scans import Scan, ScanSet, save_scans
from tests.support.mark_model_testbed import fit_record
from tests.support.project_records import save_plane

from cloudet.data.object_faces import Face, Obj, Source
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.mark_assignment import MarkPlane
from cloudet.data.operations.catalogue_marks import MarkLink
from cloudet.data.operations.catalogue_operations import replay_catalogue_command
from cloudet.data.operations.catalogue_records import object_catalogue_payload, objects_from_payload
from cloudet.surfaces.face_links import FaceLinks, link_addition_notices


@pytest.fixture
def assignments():
    target = Face("target", "Target")
    other = Face("other", "Other", photo=("Keep",), sources=[Source("mark", "second", 1)])
    objects = Objects([Obj("frame", "Frame", faces=[target, other])])
    marks = (MarkPlane("first", 0, "Front", markers=("S1", "S2", "S3"), photo=("Add", "Keep")),
             MarkPlane("second", 1, "Back", markers=("S3",)))
    links = FaceLinks(marks, {"S1": "Add", "S2": "Keep"}, frozenset({"Add", "Keep"}))
    return objects, links


def test_link_keeps_other_assignments(assignments):
    objects, links = assignments
    notices = []

    links.attach(objects, ("first", 0), "target", notices)

    assert objects.face("target").photo == ("Add",)
    assert objects.face("other").photo == ("Keep",)
    assert notices == ["S2 kept on Frame › Other.", "S3 kept on Frame › Other."]


def test_link_identifies_its_dependencies(assignments):
    objects, links = assignments
    link = links.confirmed_link(objects, ("first", 0), "target", [])

    operation = link.record_mark_assignment("target")

    assert operation.targets == ("face:target", "mark:first:0", "photo:Add")


def test_link_records_sticker_conflicts(tmp_path, assignments):
    objects, links = assignments
    links.attach(objects, ("first", 0), "target", [])
    save_objects(tmp_path, objects)

    source, = load_objects(tmp_path).face("target").sources
    assert source.excluded_stickers == ("S2", "S3")


def test_replay_keeps_linked_photos(assignments):
    objects, links = assignments
    link = links.confirmed_link(objects, ("first", 0), "target", [])

    command = link.record_mark_assignment("target")
    document = replay_catalogue_command(object_catalogue_payload(objects), command, None)

    assert objects_from_payload(document, None).face("target").photo == ("Add",)


def test_pair_keeps_its_existing_plane(assignments):
    objects, links = assignments
    notices = []

    options = tuple(links.eligible_photo_links(objects, ("Add",), "target", notices))

    assert not options
    assert "S2 kept on Frame › Other." in notices


def test_link_additions_show_a_bounded_sample_of_saved_names():
    links = tuple(MarkLink(Source("mark", "scan", number), (f"P{number}",)) for number in range(1, 6))

    assert link_addition_notices(links, include_planes=True) == [
        "Also linked 5 Mark planes (scan › p1, scan › p2, scan › p3 and 2 more).",
        "Added 5 photogrammetry points (P1, P2, P3 and 2 more).",
    ]
    assert link_addition_notices((MarkLink(Source("mark", "scan", 1)),), include_planes=False) == []


def test_stale_match_keeps_photo_unassigned(tmp_path, assignments):
    project = tmp_path
    objects, _ = assignments
    save_scans(project, ScanSet([Scan("first", "first.ply")]))
    save_plane(scan_dir(project, "first"), 0, "Front", np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
               np.arange(3), None, None, fit_summary=fit_record(n_circles=1))
    save_markers(project, MarkerSet([Observation("first", "FrontSticker", (0., 0., 0.3), kind="sticker",
                                                  normal=(0., 0., 1.), plane_id=0, circle_index=0)]))
    save_photogrammetry(project, PhotoSet([PhotoPoint("Add", (0., 0., 10.3))]))
    saved = MatchResult(Similarity(np.eye(3), np.zeros(3)), [MatchPair("Add", "FrontSticker", (0., 0., .3))], 2.0)
    save_matches(project, saved)

    links = FaceLinks.read(project)
    links.attach(objects, ("first", 0), "target", [])
    assert len(objects.face("target").sources) == 1
    assert objects.face("target").photo == ()

"""Acquire a connected region without changing the operator's object file."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.data.face_acquisition import load_face_acquisition
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.object_faces import Face, Source
from cloudet.data.object_storage import load_objects, objects_path, save_objects
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, save_photogrammetry
from cloudet.data.registration_files import covariance_path, load_registration, transforms_path
from cloudet.data.scans import Scan, load_scans, save_scans
from cloudet.data.solutions import record_solution, save_solution
from cloudet.measure.face_guides import read_face_guides
from cloudet.measure.face_inputs import measured_faces
from cloudet.measure.find_faces import find_faces
from cloudet.measure.survey_workflow import refit_after_switch
from cloudet.register.solution_store import use_in_measure
from cloudet.register.assign import mark_links
from cloudet.measure.photogrammetry_seed import photogrammetry_seed
from cloudet.register.assign import MarkPlane
from survey_testbed import photogrammetry_search_project


def find(root, *, cancelled=lambda: False):
    return find_faces(root, cancelled=cancelled, progress=lambda *_: None)


def test_keeps_original_vertex_numbers_in_both_scans(tmp_path):
    photogrammetry_search_project(tmp_path)

    find(tmp_path)

    saved = load_face_acquisition(tmp_path, "placed").faces["top"]
    assert saved.scans == ("first", "second")
    assert all(len(source.region) >= 500 and source.region.max() < 201 ** 2 for source in saved.sources)


@pytest.fixture
def sparse_face_project(tmp_path):
    photogrammetry_search_project(tmp_path)
    rows, columns = np.meshgrid(np.arange(10), np.arange(6))
    sparse_cloud = np.c_[500 + rows.ravel(), columns.ravel(), np.zeros(rows.size)]
    write_ply_xyz(tmp_path / "sparse.ply", sparse_cloud)
    scans = load_scans(tmp_path)
    scans.scans.append(Scan("sparse", "sparse.ply", fixed=True))
    save_scans(tmp_path, scans)
    registration = load_registration(tmp_path)
    registration["transforms"]["sparse"] = np.eye(4).tolist()
    registration["scans"]["sparse"] = {"fixed": True}
    store_payload(transforms_path(tmp_path), TRANSFORMS, registration, root=tmp_path)
    photos = load_photogrammetry(tmp_path)
    corners = ((499., -1., .28), (510., -1., .28), (510., 6., .28), (499., 6., .28))
    sparse_photo = [PhotoPoint(f"S{index}", corner) for index, corner in enumerate(corners)]
    save_photogrammetry(tmp_path, PhotoSet([*photos.points, *sparse_photo]))
    objects = load_objects(tmp_path)
    objects.objects[0].faces.insert(0, Face("sparse", "Sparse", photo=tuple(point.name for point in sparse_photo)))
    save_objects(tmp_path, objects)
    return tmp_path


def test_sparse_face_keeps_its_reason(sparse_face_project):
    result = find(sparse_face_project)

    assert "60 points near the pick, fewer than 200" in result.faces["sparse"].reason


def test_find_continues_to_the_next_face(sparse_face_project):
    result = find(sparse_face_project)

    assert result.faces["top"].scans == ("first", "second")
    assert not result.faces["top"].reason


def test_switch_measures_the_remaining_faces(sparse_face_project):
    root = sparse_face_project
    find(root)
    name = "s0002"
    registration = load_registration(root)
    registration["adjustment_id"] = "switched"
    registration["transforms"]["second"][1][3] = 0.1
    target = transforms_path(root, name)
    store_payload(target, TRANSFORMS, registration, root=root)
    with np.load(covariance_path(root), allow_pickle=False) as archive:
        np.savez(covariance_path(root, name), **{**dict(archive), "adjustment_id": "switched"})
    save_solution(root, record_solution(name, {}, adjustment_id="switched", transforms=target.name))
    use_in_measure(root, name)

    result = refit_after_switch(root, "switched", "placed")

    assert result.face("top").plane is not None
    assert result.face("sparse").plane is None


def test_reacquiring_keeps_manual_points(tmp_path):
    photogrammetry_search_project(tmp_path)
    objects = load_objects(tmp_path)
    manual = Source("pick", "first", region=np.arange(3))
    objects.face("top").sources.append(manual)
    save_objects(tmp_path, objects)
    index = objects_path(tmp_path)
    before = index.read_bytes()

    find(tmp_path)

    assert index.read_bytes() == before
    _, face = measured_faces(tmp_path, "placed", load_objects(tmp_path))[0]
    assert np.isin(manual.region, face.picks("first")[0].region).all()


def test_cancellation_keeps_the_previous_acquisition(tmp_path):
    photogrammetry_search_project(tmp_path)
    before = find(tmp_path)

    assert find(tmp_path, cancelled=lambda: True) is None
    saved = load_face_acquisition(tmp_path, "placed")
    assert saved.faces["top"].scans == before.faces["top"].scans


@pytest.mark.parametrize("points,message", [
    ([], "no photogrammetry points"),
    ([(0, 0, 0), (1, 0, 0)], "fewer than 3 points"),
    ([(0, 0, 0), (1, 0, 0), (2, 0, 0)], "points in a line"),
])
def test_weak_photogrammetry_has_a_specific_reason(points, message):
    with pytest.raises(ValueError, match=message):
        photogrammetry_seed(points)


def test_marks_with_stickers_on_two_faces_are_unassigned(tmp_path):
    photogrammetry_search_project(tmp_path)
    objects = load_objects(tmp_path)
    face = objects.face("top")
    face.photo = face.photo[:3]
    objects.add_face(Face("side", "Side", photo=("P4",)), "fixture")
    mark = MarkPlane("first", 4, "p4", photo=("P1", "P4"))

    linked, notices = mark_links(objects, (mark,))

    assert not linked
    assert notices == ("first › p4 has paired stickers on 2 faces.",)


def test_mark_link_uses_sticker_matches(tmp_path):
    photogrammetry_search_project(tmp_path)
    objects = load_objects(tmp_path)
    mark = MarkPlane("first", 4, "p4", photo=("P1", "P2"))

    linked, _ = mark_links(objects, (mark, replace(mark, plane_id=5, photo=())))

    assert linked == {"top": [mark]}


def test_reassigning_photo_points_refuses_the_old_automatic_regions(tmp_path):
    photogrammetry_search_project(tmp_path)
    objects = load_objects(tmp_path)
    face = objects.face("top")
    face.sources.append(Source("pick", "first", region=np.arange(3)))
    save_objects(tmp_path, objects)
    photos = load_photogrammetry(tmp_path)
    other = tuple(PhotoPoint(f"Other {point.name}", tuple(np.asarray(point.xyz) + (0, 0, 20)))
                  for point in photos.points)
    save_photogrammetry(tmp_path, PhotoSet([*photos.points, *other]))
    assert find(tmp_path).faces["top"].scans == ("first", "second")

    face.photo = tuple(point.name for point in other)
    save_objects(tmp_path, objects)

    _, current = measured_faces(tmp_path, "placed", load_objects(tmp_path))[0]
    source, = current.sources
    np.testing.assert_array_equal(source.region, np.arange(3))
    notice = read_face_guides(tmp_path).acquired.faces["top"]
    assert notice.stale and not notice.sources
    saved = load_face_acquisition(tmp_path, "placed").faces["top"]
    assert saved.inputs["photo_points"]["P1"] == [-45., -45., .28]


def test_renaming_a_face_keeps_its_automatic_regions(tmp_path):
    photogrammetry_search_project(tmp_path)
    find(tmp_path)
    objects = load_objects(tmp_path)
    objects.face("top").name = "Renamed"
    save_objects(tmp_path, objects)

    _, current = measured_faces(tmp_path, "placed", load_objects(tmp_path))[0]
    assert tuple(source.scan for source in current.sources) == ("first", "second")


def test_changing_a_search_rule_invalidates_the_cached_fit(tmp_path):
    from cloudet.data.settings import load_settings, save_settings
    from cloudet.measure.measure_records import load_active_survey
    from cloudet.measure.survey_workflow import run_survey

    photogrammetry_search_project(tmp_path)
    find(tmp_path)
    run_survey(tmp_path)
    assert load_active_survey(tmp_path).is_current
    settings = load_settings(tmp_path)

    save_settings(tmp_path, replace(settings, rules=replace(settings.rules, pick_same_face_mm=4.)))

    assert load_active_survey(tmp_path).outdated_inputs == ("settings.json",)


def test_refitting_a_paired_mark_plane_invalidates_only_its_face(tmp_path):
    from cloudet.core.plyio import read_ply_xyz
    from cloudet.data.layout import scan_dir
    from cloudet.data.markers import MarkerSet, Observation, save_markers
    from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
    from support import save_plane

    photogrammetry_search_project(tmp_path)
    objects = load_objects(tmp_path)
    objects.add_face(Face("other", "Other"))
    save_objects(tmp_path, objects)
    centre = (-45., -45., 0.)
    sticker = Observation("first", "S1", (-45., -45., .28), kind="sticker", face_xyz=centre,
                          normal=(0., 0., 1.), offset_mm=.28, plane_id=7, circle_index=0)
    save_markers(tmp_path, MarkerSet([sticker]))
    save_matches(tmp_path, MatchResult(Similarity(np.eye(3), np.zeros(3)), [MatchPair("P1", "S1")], 2.))
    points = read_ply_xyz(tmp_path / "first.ply")
    indices = np.arange(len(points))

    def store_fit(distance):
        fit = {"normal": [0., 0., 1.], "d": distance, "n_points": len(points), "inlier_local": indices}
        circle = {"circle_index": 0, "center": centre, "normal": [0., 0., 1.], "diameter_mm": 12.}
        save_plane(scan_dir(tmp_path, "first"), 7, "Upper", points, indices, None, None,
                   fit_summary={"plane": fit, "circles": [circle]})

    store_fit(0.)
    previous = find(tmp_path)
    original = next(source for source in previous.faces["top"].sources if source.mark_key == ("first", 7))
    store_fit(.2)

    displayed = read_face_guides(tmp_path).acquired
    assert displayed.faces["top"].stale
    assert not displayed.faces["other"].stale
    reacquired = find_faces(tmp_path, cancelled=lambda: False, progress=lambda *_: None, reuse=True)
    current = next(source for source in reacquired.faces["top"].sources if source.mark_key == ("first", 7))
    assert current.fingerprint != original.fingerprint


def test_preview_covers_acquired_points_outside_photo_extent(tmp_path):
    photogrammetry_search_project(tmp_path)
    outlines = {}
    find_faces(tmp_path, cancelled=lambda: False, progress=lambda *_: None,
               found=lambda _, _face, regions: outlines.update(regions))

    assert outlines.keys() == {"first", "second"}
    assert all(np.ptp(points[:, 0]) > 90 for points in outlines.values())

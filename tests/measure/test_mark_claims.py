"""Keep fitted regions consistent with the saved Mark point assignments."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.data.face_acquisition import face_acquisition_path, load_face_acquisition, read_acquisition_index, save_face_acquisition
from cloudet.data.files import capture_reads, json_digest
from cloudet.data.formats import TRANSFORMS, load_payload, store_payload
from cloudet.data.layout import scan_dir
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
from cloudet.data.object_faces import Face, Source
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.registration_files import transforms_path
from cloudet.data.scans import Scan, ScanSet, load_scans, save_scans
from cloudet.measure.face_guides import read_face_guides
from cloudet.measure.face_inputs import FaceInputAudit, owned_faces
from cloudet.measure.face_source_points import read_source_points, source_vertex_numbers
from cloudet.measure.find_faces import find_faces, revise_find
from cloudet.data.operations.find_history import find_result_key
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.survey_workflow import run_survey
from cloudet.measure.history.rows import measure_timeline
from tests.measure.test_find_faces import find, manually_claimed_mark, search_project
from tests.support.project_records import read_project_json, save_plane
from tests.support.survey_testbed import picked_project


def _inlier_attachment(root):
    record = scan_dir(root, "first") / "planes" / "plane_007.json"
    return record.parent / read_project_json(record)["fit"]["plane"]["inlier_indices_file"]


def _damage_inliers(root):
    attachment = _inlier_attachment(root)
    np.save(attachment, np.load(attachment, allow_pickle=False) + 0.5)


def test_unreadable_claim_preserves_result(manually_claimed_mark):
    root, _ = manually_claimed_mark
    result = find(root)
    assert result.faces["top"].scans == ("second",)
    path = face_acquisition_path(root, "placed")
    before = path.read_bytes()
    _damage_inliers(root)

    with pytest.raises(InvalidMeasurement, match="scan first, Mark plane 7 holds unreadable points"):
        find(root)

    assert path.read_bytes() == before


def test_unreadable_source_keeps_other_fit(manually_claimed_mark):
    root, _ = manually_claimed_mark
    assert find(root).faces["top"].scans == ("second",)
    objects = load_objects(root)

    def selected_face():
        audit = FaceInputAudit()
        (_, top), = owned_faces(root, "placed", objects, only="top", audit=audit)
        assert top.id == "top" and audit.uses_find_evidence
        source, = top.sources
        assert source.scan == "second"
        return source.region.copy()

    before = selected_face()
    _damage_inliers(root)
    np.testing.assert_array_equal(selected_face(), before)

    result = run_survey(root)

    measured = {face.face_id: face for face in result.measurement.faces}
    assert any("not integers" in note for note in measured["other"].warnings)
    assert any(sample["face"] == "top" for sample in result.measurement.point_samples)


@pytest.mark.parametrize("duplicate,restricted", [(True, False), (True, True), (False, True)])
def test_measure_refuses_repeated_mark_rows(tmp_path, duplicate, restricted):
    picked_project(tmp_path)
    points = read_ply_xyz(tmp_path / "sample.ply")
    rows = np.arange(200)
    if duplicate:
        rows[-1] = rows[-2]
    plane = {"normal": [0., 0., 1.], "d": 0., "inlier_local": np.arange(len(rows))}
    save_plane(scan_dir(tmp_path, "scan"), 1, "Panel", points[rows], rows, None, None,
               fit_summary={"plane": plane})
    source = Source("mark", "scan", 1, region=np.arange(100) if restricted else None)
    objects = load_objects(tmp_path)
    objects.face("front").sources.append(source)
    save_objects(tmp_path, objects)

    with capture_reads() as reads:
        if duplicate:
            with pytest.raises(InvalidMeasurement, match="repeated inlier vertex"):
                source_vertex_numbers(tmp_path, source, reads)
            with pytest.raises(InvalidMeasurement, match="repeated inlier vertex"):
                read_source_points(tmp_path, source, {}, reads)
        else:
            np.testing.assert_array_equal(source_vertex_numbers(tmp_path, source, reads), rows[:100])
            np.testing.assert_array_equal(read_source_points(tmp_path, source, {}, reads), points[rows[:100]])

    result = run_survey(tmp_path)
    face, = result.measurement.faces
    assert bool(any("repeated inlier vertex" in warning for warning in face.warnings)) is duplicate
    assert face.value is not None


def test_reuse_checks_claim_vertices(manually_claimed_mark):
    root, _ = manually_claimed_mark
    find(root)
    attachment = _inlier_attachment(root)
    rows = np.load(attachment, allow_pickle=False)
    rows[0] = -1
    np.save(attachment, rows)

    with pytest.raises(InvalidMeasurement, match="vertex rows outside nonnegative"):
        find_faces(root, cancelled=lambda: False, progress=lambda *_: None, reuse=True)


def test_changed_vertices_get_distinct_key(manually_claimed_mark):
    root, _ = manually_claimed_mark
    original = find(root)
    assert original.result_key and original.faces["top"].scans == ("second",)
    candidate_scans = tuple(source.scan for source in original.faces["top"].candidates.sources)
    assert candidate_scans == ("first", "second")
    attachment = _inlier_attachment(root)
    np.save(attachment, np.load(attachment, allow_pickle=False)[:400])

    measured = run_survey(root).measurement
    top = next(face for face in measured.faces if face.face_id == "top")
    assert "Find again to use the scan sources (Mark plane assignments changed since Find)." in top.warnings
    assert load_face_acquisition(root, "placed", listing=True).result_key == original.result_key
    current = find(root)

    assert current.result_key != original.result_key
    assert current.faces["top"].scans == ("first", "second")
    retained = load_face_acquisition(root, "placed", result_key=original.result_key)
    assert retained.faces["top"].scans == ("second",)


def test_changed_mark_vertices_on_an_unrelated_scan_keep_found_points(search_project):
    root = search_project
    points = read_ply_xyz(root / "first.ply")[:1_000] + [10_000., 0., 0.]
    write_ply_xyz(root / "third.ply", points)
    scans = load_scans(root)
    save_scans(root, ScanSet([*scans, Scan("third", "third.ply", fixed=True)], scans.positions))
    path = transforms_path(root)
    adjustment = load_payload(path, TRANSFORMS)
    adjustment["transforms"]["third"] = np.eye(4).tolist()
    adjustment["scans"]["third"] = {"fixed": True}
    store_payload(path, TRANSFORMS, adjustment, root=root)
    rows = np.arange(len(points))
    plane = {"normal": [0., 0., 1.], "d": 0., "n_points": len(points), "inlier_local": rows}
    scan = scan_dir(root, "third")
    save_plane(scan, 7, "Remote plane", points, rows, None, None, fit_summary={"plane": plane})
    objects = load_objects(root)
    objects.add_face(Face("other", "Other", sources=[Source("mark", "third", 7)]), "fixture")
    save_objects(root, objects)
    found = find(root)
    assert found.result_key and "third" in found.mark_claims
    top = found.faces["top"]
    assert top.scans == tuple(source.scan for source in top.candidates.sources) == ("first", "second")
    assert not top.limited_by_assignments
    mark = scan / "planes" / "plane_007.json"
    attachment = mark.parent / read_project_json(mark)["fit"]["plane"]["inlier_indices_file"]
    original = run_survey(root).measurement
    np.save(attachment, rows[:500])

    measured = run_survey(root).measurement

    previous_top = next(face for face in original.faces if face.face_id == "top")
    current_top = next(face for face in measured.faces if face.face_id == "top")
    assert len(current_top.sources) == len(previous_top.sources) == 2
    assert not any("Find again" in warning for warning in current_top.warnings)
    np.testing.assert_array_equal(current_top.value, previous_top.value)
    assert read_acquisition_index(root, "placed").acquisition.result_key == found.result_key


def test_fits_refuse_unverified_vertices(manually_claimed_mark):
    root, guide = manually_claimed_mark
    earlier = replace(find(root), result_key=None, mark_claims={"first": json_digest(guide.key)})
    save_face_acquisition(root, earlier)

    result = run_survey(root)

    top = next(face for face in result.measurement.faces if face.face_id == "top")
    assert "Find again to use the scan sources (Mark plane assignments changed since Find)." in top.warnings


def _store_without_vertex_evidence(root, result):
    objects = load_objects(root)
    _, history_rows = measure_timeline(root)
    action = history_rows[-1].operation
    prior = replace(action, values={**action.values, "assignments": json_digest(sorted(result.mark_claims))})
    key = find_result_key(prior)
    save_face_acquisition(root, replace(result, result_key=key))
    return prior, key, objects


def test_earlier_edit_refuses_unproven_rows(manually_claimed_mark):
    root, _ = manually_claimed_mark
    prior, key, objects = _store_without_vertex_evidence(root, find(root))
    attachment = _inlier_attachment(root)
    np.save(attachment, np.load(attachment, allow_pickle=False)[:400])

    with pytest.raises(InvalidMeasurement, match="original Mark vertices could not be verified"):
        revise_find(root, prior, objects, ("top",), evidence_key=key, cancelled=lambda: False)


@pytest.fixture
def automatically_linked_mark(search_project):
    root = search_project
    centre = (-45., -45., 0.)
    sticker = Observation("first", "sticker", (-45., -45., .28), kind="sticker", face_xyz=centre,
                          normal=(0., 0., 1.), offset_mm=.28, plane_id=7, circle_index=0)
    save_markers(root, MarkerSet([sticker]))
    save_matches(root, MatchResult(Similarity(np.eye(3), np.zeros(3)), [MatchPair("P1", "sticker")], 2.))
    points = read_ply_xyz(root / "first.ply")
    indices = np.arange(len(points))
    fit = {"normal": [0., 0., 1.], "d": 0., "inlier_local": indices}
    circle = {"circle_index": 0, "center": centre, "normal": [0., 0., 1.], "diameter_mm": 12.}
    save_plane(scan_dir(root, "first"), 7, "Upper", points, indices, None, None,
               fit_summary={"plane": fit, "circles": [circle]})
    return root


def test_earlier_edit_refuses_unproven_link(automatically_linked_mark):
    root = automatically_linked_mark
    result = find(root)
    assert any(source.mark_key == ("first", 7) for source in result.faces["top"].sources)
    prior, key, objects = _store_without_vertex_evidence(root, result)
    attachment = _inlier_attachment(root)
    np.save(attachment, np.load(attachment, allow_pickle=False)[:400])

    with pytest.raises(InvalidMeasurement, match="original Mark vertices could not be verified"):
        revise_find(root, prior, objects, ("top",), evidence_key=key, cancelled=lambda: False)


def test_changed_link_vertices_are_stale(automatically_linked_mark):
    root = automatically_linked_mark
    find(root)
    attachment = _inlier_attachment(root)
    np.save(attachment, np.load(attachment, allow_pickle=False)[:400])

    assert read_face_guides(root).acquired.faces["top"].stale

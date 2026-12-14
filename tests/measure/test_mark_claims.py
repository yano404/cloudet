"""Keep fitted regions consistent with the saved Mark point assignments."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz
from cloudet.data.face_acquisition import face_acquisition_path, load_face_acquisition, save_face_acquisition
from cloudet.data.layout import scan_dir
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
from cloudet.data.object_storage import load_objects
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.measure.acquisition_inputs import AcquisitionInputs
from cloudet.measure.find_faces import find_faces, revise_find
from cloudet.data.operations.find_history import find_result_key
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.survey_workflow import run_survey
from cloudet.measure.timeline import measure_timeline
from tests.measure.test_find_faces import find, manually_claimed_mark, search_project
from tests.support.project_records import read_project_json, save_plane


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
    _damage_inliers(root)

    result = run_survey(root)

    measured = {face.face_id: face for face in result.measurement.faces}
    assert any("not integers" in note for note in measured["other"].warnings)
    assert any(sample["face"] == "top" for sample in result.measurement.point_samples)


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
    attachment = _inlier_attachment(root)
    np.save(attachment, np.load(attachment, allow_pickle=False)[:400])

    current = find(root)

    assert current.result_key != original.result_key
    assert current.faces["top"].scans == ("first", "second")
    retained = load_face_acquisition(root, "placed", result_key=original.result_key)
    assert retained.faces["top"].scans == ("second",)


def test_refit_keeps_earlier_assignments(manually_claimed_mark):
    root, _ = manually_claimed_mark
    result = find(root)
    before = run_survey(root)
    objects = load_objects(root)
    inputs = AcquisitionInputs.read(root, read_project_pose_snapshot(root), objects)
    versions = inputs.acquisition_versions(objects, result.scan_input_version)
    earlier = replace(result, result_key=None, ownership_version=versions.recorded_ownership,
                      mark_claims=versions.recorded_mark_claims)
    save_face_acquisition(root, earlier)

    after = run_survey(root)

    assert after.measurement.point_samples == before.measurement.point_samples


def _store_earlier_find(root, result):
    objects = load_objects(root)
    inputs = AcquisitionInputs.read(root, read_project_pose_snapshot(root), objects)
    versions = inputs.acquisition_versions(objects, result.scan_input_version)
    _, history_rows = measure_timeline(root)
    action = history_rows[-1].operation
    prior = replace(action, values={**action.values, "assignments": versions.recorded_ownership})
    key = find_result_key(prior)
    save_face_acquisition(root, replace(result, result_key=key, ownership_version=versions.recorded_ownership,
                                       mark_claims=versions.recorded_mark_claims))
    return prior, key, objects


def test_earlier_edit_refuses_unproven_rows(manually_claimed_mark):
    root, _ = manually_claimed_mark
    prior, key, objects = _store_earlier_find(root, find(root))
    attachment = _inlier_attachment(root)
    np.save(attachment, np.load(attachment, allow_pickle=False)[:400])

    with pytest.raises(InvalidMeasurement, match="Run Find again to use changed points"):
        revise_find(root, prior, objects, ("top",), evidence_key=key, cancelled=lambda: False)


def test_earlier_edit_refuses_unproven_link(search_project):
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
    result = find(root)
    assert any(source.mark_key == ("first", 7) for source in result.faces["top"].sources)
    prior, key, objects = _store_earlier_find(root, result)
    attachment = _inlier_attachment(root)
    np.save(attachment, np.load(attachment, allow_pickle=False)[:400])

    with pytest.raises(InvalidMeasurement, match="recorded a Mark plane without its vertices"):
        revise_find(root, prior, objects, ("top",), evidence_key=key, cancelled=lambda: False)

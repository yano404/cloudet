"""Keep fitted regions consistent with the saved Mark point assignments."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.data.face_acquisition import face_acquisition_path, load_face_acquisition, save_face_acquisition
from cloudet.data.layout import scan_dir
from cloudet.data.object_storage import load_objects
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.measure.acquisition_inputs import AcquisitionInputs
from cloudet.measure.find_faces import find_faces, revise_find
from cloudet.measure.find_recording import find_result_key
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.survey_workflow import run_survey
from cloudet.measure.timeline import measure_timeline
from tests.measure.test_find_faces import find, manually_claimed_mark, search_project
from tests.support.project_records import read_project_json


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


def test_earlier_edit_refuses_unproven_rows(manually_claimed_mark):
    root, _ = manually_claimed_mark
    result = find(root)
    objects = load_objects(root)
    inputs = AcquisitionInputs.read(root, read_project_pose_snapshot(root), objects)
    versions = inputs.acquisition_versions(objects, result.scan_input_version)
    _, history_rows = measure_timeline(root)
    action = history_rows[-1].operation
    prior = replace(action, values={**action.values, "assignments": versions.recorded_ownership})
    key = find_result_key(prior)
    save_face_acquisition(root, replace(result, result_key=key, ownership_version=versions.recorded_ownership,
                                       mark_claims=versions.recorded_mark_claims))
    attachment = _inlier_attachment(root)
    np.save(attachment, np.load(attachment, allow_pickle=False)[:400])

    with pytest.raises(InvalidMeasurement, match="Run Find again to use changed points"):
        revise_find(root, prior, objects, ("top",), evidence_key=key, cancelled=lambda: False)

"""Keep both halves of a split after its automatic assignment becomes stale."""

import numpy as np

from cloudet.data.face_acquisition import load_face_acquisition
from cloudet.data.object_storage import load_objects, objects_version
from cloudet.measure.face_inputs import measured_faces
from cloudet.measure.find_faces import find_faces
from cloudet.measure.inspection_edits import separate_face
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey
from tests.support.survey_testbed import photogrammetry_search_project


def test_split_keeps_both_regions(tmp_path):
    """Splitting keeps both halves of the acquired scan regions."""
    photogrammetry_search_project(tmp_path)
    find_faces(tmp_path, cancelled=lambda: False, progress=lambda *_: None)
    run_survey(tmp_path)
    result = load_active_survey(tmp_path)
    original = load_face_acquisition(tmp_path, result.solution.identity).faces["top"]
    numbers = {source.scan: source.region for source in original.sources}
    assert set(numbers) == {"first", "second"}
    assert all(len(region) >= 40_000 for region in numbers.values())

    edit = separate_face(tmp_path, "top", result, lambda uv: uv[:, 0] < 0,
                         expected_version=objects_version(tmp_path))
    run_survey(tmp_path)
    recorded = load_active_survey(tmp_path)
    objects = load_objects(tmp_path)
    effective = {face.id: face for _, face in measured_faces(tmp_path, recorded.solution.identity, objects)}
    for scan, before in numbers.items():
        left = effective["top"].picks(scan)[0].region
        right = effective[edit.face_to_select].picks(scan)[0].region
        assert not np.intersect1d(left, right).size
        np.testing.assert_array_equal(np.union1d(left, right), before)
    assert len(effective["top"].photo) == len(effective[edit.face_to_select].photo) == 2
    assert all(recorded.face(identity).plane is not None for identity in ("top", edit.face_to_select))

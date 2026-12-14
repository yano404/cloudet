"""Keep assigned Mark fits usable after normalizing their records."""

import json

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz
from cloudet.data.calculation_values import calculation_input_version
from cloudet.data.formats import MARK_PLANE, load_payload
from cloudet.data.input_versions import measurement_version_changes
from cloudet.data.layout import scan_dir
from cloudet.data.object_faces import Source
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.records import read_record, record_input
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.measure.measure_survey import measure_survey
from cloudet.migrate.project_formats import migrate_project
from tests.support.project_records import save_plane
from tests.support.survey_testbed import picked_project


@pytest.fixture
def converted_assignment(project_root, measurement_record):
    picked_project(project_root)
    baseline = measure_survey(project_root).faces[0].value
    directory = scan_dir(project_root, "scan")
    points = read_ply_xyz(project_root / "sample.ply")
    indices = np.arange(len(points))
    fit = {"plane": {"normal": [0., 0., 1.], "d": 0., "inlier_source": indices}}
    path = save_plane(directory, 1, "Surface", points, indices, None, None, fit_summary=fit)
    payload = load_payload(path, MARK_PLANE)
    plane = payload["fit"]["plane"]
    plane["abcd"] = [*plane.pop("normal"), plane.pop("d")]
    original = json.dumps(payload).encode("utf-8")
    path.write_bytes(original)
    relative = path.relative_to(project_root).as_posix()
    previous = record_input("plane", relative, original)
    version = calculation_input_version(project_root, relative, original, measurement=True)
    measured = measurement_record([{**previous, "values": version}])
    objects = load_objects(project_root)
    objects.face("front").sources = [Source("mark", "scan", plane_id=1, fingerprint=previous["digest"])]
    save_objects(project_root, objects)
    migrate_project(project_root)
    return path, baseline, read_record(measured, MEASURE_RESULTS)["inputs"]


def test_preserves_fitted_plane(project_root, converted_assignment):
    _, expected, _ = converted_assignment
    np.testing.assert_array_equal(measure_survey(project_root).faces[0].value, expected)


def test_preserves_measurement_input(project_root, converted_assignment):
    _, _, versions = converted_assignment
    assert measurement_version_changes(project_root, versions) == {}


def test_record_edit_changes_version(project_root, converted_assignment):
    path, _, versions = converted_assignment
    document = json.loads(path.read_bytes())
    document["body"]["name"] = "Renamed"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert measurement_version_changes(project_root, versions) == {versions[0]["path"]: "changed"}

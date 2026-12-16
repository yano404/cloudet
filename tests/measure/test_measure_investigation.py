"""Review reasons survive reading both versions of a saved Measure result."""


import json
from math import sqrt

import numpy as np
import pytest

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.calculation_values import FITTED_PHOTO_INPUT_VERSION, fitted_photo_input_version
from cloudet.data.formats import RECIPE, TRANSFORMS, store_payload
from cloudet.data.layout import scan_dir
from cloudet.data.object_faces import Face, Obj, Source
from cloudet.data.object_storage import save_objects
from cloudet.data.objects import Objects
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.records import UnsupportedRecord
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.measure_survey import measure_survey
from cloudet.measure.review_sources import review_sources
from cloudet.measure.source_comparison import compare_survey
from cloudet.data.survey.investigations import Investigation
from cloudet.data.survey.paths import SURVEY_RECIPE
from cloudet.measure.survey_workflow import run_survey
from tests.support.project_records import save_plane
from tests.support.survey_testbed import picked_project


@pytest.fixture
def result_file(tmp_path):
    picked_project(tmp_path)
    return run_survey(tmp_path).saved


def _with_register_reason(result_file, version):
    doc = json.loads(result_file.read_bytes())
    doc["version"] = version
    row = doc["body"]["comparisons"]["front"][0]
    if version == 1:
        row.pop("investigation")
        row["advice"] = "Open scan in Register and check this face's assignment."
    else:
        row["investigation"] = "register"
    result_file.write_text(json.dumps(doc))
    return result_file.read_bytes()


def test_saved_reason_resolves_investigation(result_file, tmp_path):
    """Saved reason resolves to the same investigation."""
    _with_register_reason(result_file, 2)
    source, = review_sources(load_active_survey(tmp_path), "front")

    assert source.investigation is Investigation.REGISTER


def test_old_result_is_refused(result_file, tmp_path):
    original = _with_register_reason(result_file, 1)
    with pytest.raises(UnsupportedRecord, match="unsupported version"):
        load_active_survey(tmp_path)

    assert result_file.read_bytes() == original


def test_results_store_reason_code(result_file):
    """New results store the reason without the wording."""
    document = json.loads(result_file.read_bytes())
    source, = document["body"]["comparisons"]["front"]

    assert (document["version"], source["investigation"], "advice" in source) == (2, "one_source", False)


def test_unknown_investigation_is_refused(result_file, tmp_path):
    document = json.loads(result_file.read_bytes())
    document["body"]["comparisons"]["front"][0]["investigation"] = "unknown"
    result_file.write_text(json.dumps(document))

    before = result_file.read_bytes()
    with pytest.raises(ValueError, match="invalid comparison reason"):
        load_active_survey(tmp_path)
    assert result_file.read_bytes() == before


def _same_scan_comparison(root, variance_factor, offset_factor, cross_scan, other_height, third_source):
    grid = np.arange(-97.5, 100., 5.)
    xx, yy = np.meshgrid(grid, grid, indexing="ij")
    exact = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    rows = np.arange(len(exact))
    variance = 2.0 ** -72
    block_signs = (-1.) ** (np.floor(exact[:, 0] / 50) + np.floor(exact[:, 1] / 50))
    rough = exact.copy()
    rough[:, 2] = offset_factor * sqrt(variance) + sqrt(13 * variance_factor * variance) * block_signs
    write_ply_xyz(root / "A.ply", np.vstack((exact, rough)))
    write_ply_xyz(root / "B.ply", exact + (0., 0., other_height))
    save_scans(root, ScanSet([Scan("A", "A.ply", n_points=2 * len(rows)), Scan("B", "B.ply", n_points=len(rows))]))
    plane = {"normal": [0., 0., 1.], "d": 0., "inlier_local": rows}
    save_plane(scan_dir(root, "A"), 1, "Mark", exact, rows, None, None, fit_summary={"plane": plane})
    sources = [Source("mark", "A", 1), Source("pick", "A", region=rows + len(rows))]
    if third_source:
        sources.append(Source("pick", "B", region=rows))
    save_objects(root, Objects(unassigned=[Face("front", "Front", sources=sources)]))
    store_payload(root / SURVEY_RECIPE, RECIPE, {"faces": {"front": {"face_id": "front"}}}, root=root)
    registration = {"adjustment_id": "synthetic", "reference": {"kind": "scan"}, "converged": True,
                    "transforms": {scan: np.eye(4).tolist() for scan in ("A", "B")}, "origin": [0., 0., 0.]}
    store_payload(transforms_path(root), TRANSFORMS, registration, root=root)
    covariance = np.zeros((12, 12))
    covariance[np.ix_([5, 11], [5, 11])] = [[2.0 ** -20, cross_scan], [cross_scan, 4.0]]
    np.savez(covariance_path(root), covariance=covariance, scan_ids=np.array(["A", "B"]), scan_columns=[0, 6],
             origin=np.zeros(3), adjustment_id="synthetic")


@pytest.mark.parametrize("variance,offset,cross_scan,other_height,third,expected", [
    (1, 4, 0.0, 6.0, True, Investigation.REGIONS),
    (1, 4, 2.0 ** -13, 6.0, True, Investigation.REGIONS),
    (2, 4, 0.0, 6.0, True, Investigation.REGIONS),
    (1, 1, 0.0, 6.0, True, Investigation.REGISTER),
    (0, 0, 0.0, 6.0, True, Investigation.REGISTER),
    (1, 4, 0.0, 0.0, True, None),
    (1, 4, 0.0, 6.0, False, Investigation.UNAVAILABLE),
])
def test_same_scan_investigation_saved(tmp_path, variance, offset, cross_scan, other_height, third, expected):
    _same_scan_comparison(tmp_path, variance, offset, cross_scan, other_height, third)

    run_survey(tmp_path)
    record = load_active_survey(tmp_path)
    sources = record.body["comparisons"]["front"]
    reviewed = review_sources(record, "front")

    assert len(sources) == 2 + third
    assert [row["investigation"] for row in sources[:2]] == [expected, expected]
    assert [result.investigation for result in reviewed[:2]] == [expected, expected]
    if not third:
        assert all(row["position_p"] is None and row["tilt_p"] is None for row in sources)
    elif variance == 0:
        assert all(row["tilt_p"] is None for row in sources)


def test_photo_point_probabilities_reopen(tmp_path):
    picked_project(tmp_path, with_photo=True)

    run_survey(tmp_path)
    record = load_active_survey(tmp_path)
    photo = next(row for row in record.body["comparisons"]["front"] if row["label"] == "photogrammetry")
    points = photo["points"]

    assert record.is_current
    assert [point["name"] for point in points] == ["ZBOXU1", "ZBOXU2", "ZBOXU3", "ZBOXU4"]
    assert [point["sigma_mm"] for point in points] == pytest.approx(
        [0.029021010078537687, 0.02904654253808185, 0.029056965737432525, 0.029055573288494282]
    )
    assert [point["p"] for point in points] == pytest.approx(
        [5.705169783288023e-11, 4.1284699010501527e-11, 1.0661815927570906e-5, 9.537726292312761e-14],
        abs=0,
    )


def _mixed_photo_face(root, scale, origin_x, cross_factor=1., conditional_case=None):
    side = 128.
    xyz = np.array([(x, y, 0.) for x in np.arange(-97.5, 100., 5.) for y in np.arange(-97.5, 100., 5.)])
    write_ply_xyz(root / "surface.ply", xyz)
    save_scans(root, ScanSet([Scan("S", "surface.ply", n_points=len(xyz))]))
    front_names = ("F1", "F2", "F3")
    back_names = ("B1", "B2", "B3")
    triangle = ((0., 0.), (side / scale, 0.), (0., side / scale))
    first_covariance = None if conditional_case is None else np.diag([1., 1., conditional_case[1]])
    points = PhotoSet([PhotoPoint(name, (x, y, z), covariance=first_covariance if name == "F1" else None)
                       for names, z in ((front_names, 0.), (back_names, -100.))
                       for name, (x, y) in zip(names, triangle)], sigma_mm=1.)
    save_photogrammetry(root, points)
    front = Face("front", "Front", photo=front_names, sources=[Source("pick", "S", region=np.arange(len(xyz)))])
    save_objects(root, Objects(objects=[Obj("box", "Box", faces=[front, Face("back", "Back", photo=back_names)])]))
    store_payload(root / SURVEY_RECIPE, RECIPE, {"faces": {"front": {"face_id": "front"}}}, root=root)
    origin = [origin_x, 0., 0.]
    registration = {
        "adjustment_id": "mixed-photo", "reference": {"kind": "photogrammetry"}, "converged": True,
        "transforms": {"S": np.eye(4).tolist()}, "origin": origin,
        "photogrammetry": {"similarity": {"rotation": np.eye(3).tolist(), "translation": [0., 0., .285],
                                         "scale": scale}},
        FITTED_PHOTO_INPUT_VERSION: fitted_photo_input_version(points, front_names),
    }
    store_payload(transforms_path(root), TRANSFORMS, registration, root=root)
    # The first photo point's height affects the scan height by scale, with no
    # effect at the other two corners. Move the twists to the saved origin.
    response = np.zeros((6, 9))
    response[[0, 1, 5], 2] = [-scale / side, scale / side, scale]
    change = np.eye(6)
    change[5, 1] = -origin_x
    shared_response = change @ response
    independent = change @ np.diag([side ** -2] * 3 + [1., 1., .0004]) @ change.T
    photo_covariance = np.eye(9)
    if conditional_case is None:
        pose_covariance = shared_response @ shared_response.T + independent
        cross = cross_factor * shared_response
    else:
        pose_variance, photo_variance, cross_covariance = conditional_case
        pose_covariance = np.diag([side ** -2] * 3 + [1., 1., pose_variance])
        photo_covariance[2, 2] = photo_variance
        cross = np.zeros_like(shared_response)
        cross[5, 2] = cross_covariance
    np.savez(covariance_path(root), covariance=pose_covariance,
             scan_ids=["S"], scan_columns=[0], origin=origin, adjustment_id="mixed-photo",
             photo_names=front_names, photo_covariance=photo_covariance, photo_cross=cross)


@pytest.mark.parametrize("scale,origin_x", [(0.7, 0.), (0.999999, 0.), (1., 38.4), (1., 0.)])
def test_photo_point_comparison_keeps_independent_error_at_cancellation(tmp_path, scale, origin_x):
    _mixed_photo_face(tmp_path, scale, origin_x, cross_factor=1.)

    (_, comparisons), = compare_survey(measure_survey(tmp_path), "front")
    run_survey(tmp_path)
    record = load_active_survey(tmp_path)
    scan, photo = review_sources(record, "front")
    point = photo.comparison.points[0]

    assert record.is_current
    assert point.name == "F1"
    assert point.sigma_mm == comparisons[1].points[0].sigma_mm
    # Half of the difference between independent thickness and vertical scan
    # errors remains. Each unweighted variance is 0.0004 mm².
    assert point.sigma_mm == pytest.approx(sqrt(.0002), rel=1e-10)
    assert [scan.investigation, photo.investigation] == [None, None]


def test_photo_point_comparison_without_pose_cross(tmp_path):
    _mixed_photo_face(tmp_path, scale=1., origin_x=38.4, cross_factor=0.)

    run_survey(tmp_path)
    _, photo = review_sources(load_active_survey(tmp_path), "front")

    assert photo.comparison.points[0].sigma_mm == pytest.approx(sqrt(.5002), rel=1e-10)
    assert photo.investigation is None


def test_mixed_face_rejects_indefinite_conditional_pose(tmp_path):
    _mixed_photo_face(tmp_path, scale=1., origin_x=38.4, cross_factor=2.)

    with pytest.raises(CalculationRefused, match="conditional pose covariance"):
        run_survey(tmp_path)


@pytest.mark.parametrize("case", [(3., 24843., 273.), (5., 45., 15.)])
def test_mixed_face_saves_exactly_conditional_pose(tmp_path, case):
    _mixed_photo_face(tmp_path, scale=1., origin_x=0., conditional_case=case)

    measured = measure_survey(tmp_path)
    (_, compared), = compare_survey(measured, "front")
    run_survey(tmp_path)
    record = load_active_survey(tmp_path)
    scan, photo = review_sources(record, "front")

    assert measured.shared.connection[5, 5] == 0.
    assert record.is_current
    assert photo.comparison.points == compared[1].points
    assert [scan.investigation, photo.investigation] == [None, None]


def test_mixed_face_comparison_reaches_exact_conditional_pose(tmp_path):
    _mixed_photo_face(tmp_path, scale=1., origin_x=0., conditional_case=(3., 1323., 63.))

    measured = measure_survey(tmp_path)
    (_, compared), = compare_survey(measured, "front")

    assert measured.shared.connection[5, 5] == 0.
    assert compared[1].points[0].sigma_mm == pytest.approx(36.373072443779634)
    assert [scan.investigation for scan in compared] == [None, None]

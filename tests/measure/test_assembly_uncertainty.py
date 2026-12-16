"""Exercise persisted uncertainty through the displayed values and both exports."""

import json
from dataclasses import replace
from math import sqrt
from re import escape
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.cli import main
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.covariance_numerics import propagate_covariance, require_positive_covariance
from cloudet.data.calculation_values import FITTED_PHOTO_INPUT_VERSION, fitted_photo_input_version
from cloudet.data.formats import RECIPE, TRANSFORMS, load_payload, store_payload
from cloudet.data.photogrammetry import PhotoPoint, load_photogrammetry, save_photogrammetry
from cloudet.data.records import write_record
from cloudet.data.registration_files import covariance_path, transforms_path
from cloudet.data.survey.centre_size_recipe import OppositeFaces, add_centre_sizes
from cloudet.data.survey.editable_recipe import add_operation, available_geometry, recipe_from_result
from cloudet.data.survey.export_preferences import export_preferences_path
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import result_path
from cloudet.data.survey.result_format import MEASURE_RESULTS, validate_survey_record
from cloudet.measure import survey_assembly
from cloudet.measure.assembly_covariance import AssemblyErrors, IndependentFaceErrors, assembly_covariance_parts
from cloudet.measure.differential import Differential
from cloudet.measure.export_selection import displayed_assembly_rows
from cloudet.measure.face_covariance import SharedErrorResponse, SharedFaceErrors
from cloudet.measure.measure_export import export_measure, measure_requirements
from cloudet.measure.measure_records import load_active_survey, save_survey_export
from cloudet.measure.measure_survey import measure_survey
from cloudet.measure.review_sources import review_sources
from cloudet.measure.source_comparison import compare_survey
from cloudet.measure.survey_workflow import run_survey
from tests.measure.test_measure_investigation import _mixed_photo_face
from tests.support.survey_testbed import fixed_adjustment, opposing_faces_project, opposing_scans_project


def _dimension_record(project, *, across_scans=False):
    project.mkdir()
    if across_scans:
        opposing_scans_project(project)
        fixed_adjustment(project, "active", translations={"scan": (0, 0, 0), "other": (0, 0, 0)})
    else:
        opposing_faces_project(project)
    run_survey(project)
    record = load_active_survey(project)
    planes = {choice.identity: choice for choice in available_geometry(record, {})}
    pairs = (OppositeFaces("x", planes["left"], planes["right"]),
             OppositeFaces("y", None, None), OppositeFaces("z", None, None))
    recipe = add_centre_sizes(recipe_from_result(record), "housing", "Housing", pairs)
    add_operation(recipe, action="offset", name="raised", choices={"plane": planes["left"]},
                  values={"distance_mm": 2.0})
    recipe.pop("export", None)
    path = project / "dimensions_recipe.json"
    store_payload(path, RECIPE, recipe, root=project)
    return run_survey(project, recipe_path=path).saved


@pytest.fixture
def dimensions(tmp_path):
    project = tmp_path / "project"
    return project, _dimension_record(project), tmp_path / "dimensions.json"


def _fit_uncertainty(matrix):
    zero = np.zeros_like(matrix).tolist()
    return {"combined": {"covariance": np.asarray(matrix).tolist()},
            "connection": {"covariance": zero}, "fit": {"covariance": np.asarray(matrix).tolist()},
            "photogrammetry": {"covariance": zero}}


@pytest.mark.parametrize(("across_scans", "sigma_um", "status"), [
    (False, 50, "meets"), (False, 300, "exceeds"),
    (False, 99.99, "meets"), (False, 100, "exceeds"), (False, 100.01, "exceeds"),
    (True, 199.99, "meets"), (True, 200, "exceeds"), (True, 200.01, "exceeds"),
])
def test_variance_reaches_both_outputs(tmp_path, across_scans, sigma_um, status):
    project = tmp_path / "project"
    saved = _dimension_record(project, across_scans=across_scans)
    document = json.loads(saved.read_text())
    body = document["body"]
    measured, = body["assembly"]["measurements"]
    assert all(part.keys() == {"covariance"} for part in measured["uncertainty"].values())
    measured["uncertainty"] = _fit_uncertainty([[sigma_um ** 2 / 1_000_000]])
    before = replace(load_active_survey(project), body=body)
    validate_survey_record(body, body["solution_id"])
    write_record(saved, MEASURE_RESULTS, body, root=project, inputs=document["inputs"])
    saved_bytes = saved.read_bytes()

    after = load_active_survey(project)
    displayed, = (row for row in displayed_assembly_rows(after) if row.measurement)
    assert displayed == next(row for row in displayed_assembly_rows(before) if row.measurement)
    assert displayed.uncertainty["combined"] == pytest.approx((sigma_um,))
    assert displayed.sigma_units == ("µm",)
    limit = 200 if across_scans else 100
    scope = "across_scans" if across_scans else "one_scan"
    requirement = {"scope": scope, "limit_um": limit, "status": status}
    assert measure_requirements(after, (displayed,)) == {displayed.identity: requirement}

    destination = tmp_path / "dimensions.json"
    export_measure(project, destination, chosen=(measured["id"],))
    for path in (destination, destination.with_name("dimensions_summary.json")):
        row, = json.loads(path.read_text())["body"]["measures"]
        assert row["uncertainty"]["combined"] == pytest.approx([sigma_um])
        assert row["uncertainty_units"] == ["µm"]
        assert row["requirement"] == requirement
    assert saved.read_bytes() == saved_bytes


@pytest.mark.parametrize(("matrix", "unit", "message"), [
    ([[-0.09]], "mm", "nonnegative variances"), ([[float("inf")]], "mm", "finite values"),
    ([[0.09, 0.0]], "mm", "expected 1 components"), ([[0.09]], "deg", "expected 'mm'"),
])
def test_invalid_variance_blocks_export(dimensions, matrix, unit, message):
    project, saved, destination = dimensions
    document = json.loads(saved.read_text())
    measured, = document["body"]["assembly"]["measurements"]
    measured["uncertainty"]["combined"]["covariance"] = matrix
    measured["unit"] = unit
    write_record(saved, MEASURE_RESULTS, document["body"], root=project, inputs=document["inputs"])

    with pytest.raises(CalculationRefused, match=message):
        export_measure(project, destination)
    assert not destination.exists()
    assert not destination.with_name("dimensions_summary.json").exists()


def _check_cli_refusal(dimensions, capsys, message):
    project, saved, destination = dimensions
    result_before = saved.read_bytes()
    preferences = export_preferences_path(project)
    preferences_before = preferences.read_bytes()

    with pytest.raises(InvalidMeasurement, match=escape(message)):
        load_active_survey(project)
    recipe = project / "dimensions_recipe.json"
    assert main(["measure", "build", str(project), "--recipe", str(recipe)]) == 1
    assert message in capsys.readouterr().err
    assert main(["measure", "export", str(project), str(destination)]) == 1
    assert message in capsys.readouterr().err
    assert saved.read_bytes() == result_before
    assert preferences.read_bytes() == preferences_before
    assert not destination.exists()
    assert not destination.with_name("dimensions_summary.json").exists()


@pytest.mark.parametrize(("defect", "message"), [
    ("indefinite", "positive semidefinite"),
    ("asymmetric", "symmetric covariance"),
    ("off-diagonal", "sum of the contributions"),
    ("missing", "missing covariance for photogrammetry"),
    ("missing combined", "missing covariance for combined"),
    ("combined-small", "sum of the contributions"),
])
def test_invalid_parts_refuse_measurement(dimensions, capsys, defect, message):
    project, saved, _ = dimensions
    save_survey_export(project, load_active_survey(project), ("raised",))
    document = json.loads(saved.read_bytes())
    assembly = document["body"]["assembly"]
    if defect == "combined-small":
        uncertainty = _fit_uncertainty([[0.0025]])
        uncertainty["connection"]["covariance"] = [[0.09]]
        assembly["measurements"][0]["uncertainty"] = uncertainty
    else:
        uncertainty = _fit_uncertainty(np.diag([0.0, 1e-12, 1e-12, 0.0025]))
        assembly["planes"]["raised"]["uncertainty"] = uncertainty
        if defect == "missing":
            uncertainty.pop("photogrammetry")
        elif defect == "missing combined":
            uncertainty.pop("combined")
        elif defect == "off-diagonal":
            matrix = uncertainty["combined"]["covariance"]
            matrix[1][2] = matrix[2][1] = 0.5e-12
        else:
            matrix = uncertainty["fit"]["covariance"]
            if defect == "indefinite":
                matrix[1][2] = matrix[2][1] = 2e-12
            else:
                matrix[1][2] = 0.5e-12
    write_record(saved, MEASURE_RESULTS, document["body"], root=project, inputs=document["inputs"])

    _check_cli_refusal(dimensions, capsys, message)


@pytest.mark.parametrize("location", ["face", "source"])
def test_invalid_face_covariance_sum(dimensions, capsys, location):
    project, saved, _ = dimensions
    save_survey_export(project, load_active_survey(project), ("raised",))
    document = json.loads(saved.read_bytes())
    face = document["body"]["faces"]["left"]
    record = face if location == "face" else face["sources"][0]
    record["covariance"]["combined"][0][0] += 1.0
    write_record(saved, MEASURE_RESULTS, document["body"], root=project, inputs=document["inputs"])

    _check_cli_refusal(dimensions, capsys, "sum of the contributions")


@pytest.mark.parametrize("location", ["face", "source"])
@pytest.mark.parametrize("present", [True, False])
def test_fitted_face_requires_combined(dimensions, capsys, location, present):
    project, saved, _ = dimensions
    save_survey_export(project, load_active_survey(project), ("raised",))
    document = json.loads(saved.read_bytes())
    face = document["body"]["faces"]["left"]
    record = face if location == "face" else face["sources"][0]
    if present:
        record["covariance"]["combined"] = None
    else:
        record["covariance"].pop("combined")
    write_record(saved, MEASURE_RESULTS, document["body"], root=project, inputs=document["inputs"])

    expected = "faces.left" if location == "face" else "faces.left.sources[0]"
    _check_cli_refusal(dimensions, capsys, f"{expected}.covariance.combined")


def test_unfitted_source_has_no_combined(dimensions):
    project, saved, _ = dimensions
    document = json.loads(saved.read_bytes())
    face = document["body"]["faces"]["left"]
    source = face["sources"][0]
    face.pop("plane")
    face.pop("anchor_xyz_mm")
    face.pop("covariance")
    source["covariance"].update(fit=None, combined=None)
    write_record(saved, MEASURE_RESULTS, document["body"], root=project, inputs=document["inputs"])

    loaded = load_active_survey(project).body["faces"]["left"]
    assert "plane" not in loaded
    assert loaded["sources"][0]["covariance"] == source["covariance"]


def test_singular_scaled_parts_can_cancel(dimensions):
    project, saved, _ = dimensions
    document = json.loads(saved.read_bytes())
    values = document["body"]["assembly"]["planes"]["raised"]
    connection = np.outer([1e-60, 1e60, 0, 0], [1e-60, 1e60, 0, 0])
    fit = np.outer([1e-60, -1e60, 0, 0], [1e-60, -1e60, 0, 0])
    total = connection + fit
    assert total[0, 1] == 0
    values["uncertainty"] = _fit_uncertainty(total)
    values["uncertainty"]["connection"]["covariance"] = connection.tolist()
    values["uncertainty"]["fit"]["covariance"] = fit.tolist()
    write_record(saved, MEASURE_RESULTS, document["body"], root=project, inputs=document["inputs"])

    assert load_active_survey(project).body["assembly"]["planes"]["raised"]["uncertainty"] == values["uncertainty"]


@pytest.mark.parametrize(("slope", "variance"), [(-3.0, 0.0), (np.nextafter(-3.0, -np.inf), 2.0 ** -102)])
def test_near_cancellation_keeps_variance(slope, variance):
    correlated = np.array([[1.0, 3.0], [3.0, 9.0]])
    actual = propagate_covariance([slope, 1.0], correlated, "connection")
    np.testing.assert_array_equal(actual, [[variance]])


@pytest.mark.parametrize("reverse", [False, True])
def test_smallest_subnormal_survives(reverse):
    smallest = float.fromhex("0x0.0000000000001p-1022")
    covariance = np.diag([1.0, smallest])
    gradient = np.array([[1.0, 0.25], [0.0, 4.0]])
    expected = np.array([[1.0, smallest], [smallest, 16 * smallest]])
    if reverse:
        gradient, expected = gradient[::-1], expected[::-1, ::-1]

    actual = propagate_covariance(gradient, covariance, "subnormal covariance")

    np.testing.assert_array_equal(actual, expected)
    require_positive_covariance(actual, "subnormal covariance")


def test_cancellation_preserves_rank_one():
    slope = 2.0 ** -22 + 2.0 ** -51
    covariance = np.array([[1.0, 3.0], [3.0, 9.0]])
    gradient = [[-3.0 - slope, 1.0], [1.0, 0.0]]

    actual = propagate_covariance(gradient, covariance, "rank-one covariance")

    np.testing.assert_array_equal(actual, [[slope ** 2, -slope], [-slope, 1.0]])
    require_positive_covariance(actual, "rank-one covariance")


def test_true_negative_is_refused():
    with pytest.raises(CalculationRefused, match="nonnegative propagated variances"):
        propagate_covariance([1.0], [[-0.09]], "connection")


def test_assembly_composes_derivatives_before_shared_covariance():
    independent = (IndependentFaceErrors(np.eye(3), np.zeros((3, 3)), np.zeros((3, 3))),)
    connection = SharedErrorResponse(np.ones((3, 1)), np.eye(1))
    photo = SharedErrorResponse(np.zeros((3, 0)), np.zeros((0, 0)))
    errors = AssemblyErrors(connection, photo, independent, None)

    uncertainty = survey_assembly._propagate([2.0 ** 53, 1., -2.0 ** 53], errors)

    assert uncertainty["connection"]["covariance"] == [[1.]]
    assert uncertainty["combined"]["covariance"] == [[1.]]


@pytest.mark.parametrize("direct,indirect,selected", [
    (-1.5, 0., []),
    (np.nextafter(-1.5, np.inf), 0., [2.0 ** -52]),
    (np.nextafter(-1.5, -np.inf), 0., [-2.0 ** -52]),
    (-1.5, 2., [2.]),
])
def test_assembly_uses_same_composed_photo_response_for_validation_and_projection(direct, indirect, selected):
    shared = SharedFaceErrors(np.zeros((1, 1)), np.eye(2), np.array([[1.5, indirect]]), {}, {})
    source = SimpleNamespace(fit=np.zeros((3, 3)), photo_noise=np.zeros((3, 3)))
    derivative = np.array([[1., direct, 0.], [0., 0., 0.], [0., 0., 0.]])
    face = SimpleNamespace(derivative=derivative, sources=(source,), gain=np.eye(3), assumed_error_mm=None)
    parts = assembly_covariance_parts([face], shared)

    parts.validate()
    scale = 1. + 2.0 ** -52
    covariance = survey_assembly._propagate([scale, 0., 0.], parts)

    np.testing.assert_array_equal(parts.photogrammetry.derivative[0], selected)
    assert covariance["photogrammetry"]["covariance"] == [[sum((scale * value) ** 2 for value in selected)]]


@pytest.mark.parametrize("response,direct", [(1.5, 2.0 ** -54), (2.0 ** 53, 1.), (1.5, 0.)])
@pytest.mark.parametrize("reverse", [False, True])
def test_assembly_keeps_photo_difference_across_faces(response, direct, reverse):
    shared = SharedFaceErrors(np.zeros((1, 1)), np.eye(2), np.array([[response, 2.]]), {}, {})
    source = SimpleNamespace(fit=np.zeros((3, 3)), photo_noise=np.zeros((3, 3)))
    faces = [
        SimpleNamespace(derivative=np.array([[1., value, 0.], [0., 0., 0.], [0., 0., 0.]]),
                        sources=(source,), gain=np.eye(3), assumed_error_mm=None)
        for value in (0., direct)
    ]
    difference = np.array([-1., 0., 0., 1., 0., 0.])
    if reverse:
        faces.reverse()
        difference = difference.reshape(2, 3)[::-1].ravel()
    parts = assembly_covariance_parts(faces, shared)
    parts.validate()

    covariance = survey_assembly._propagate(difference, parts)

    assert covariance["photogrammetry"]["covariance"] == [[direct ** 2]]
    assert covariance["combined"]["covariance"] == [[direct ** 2]]


def test_near_cancel_keeps_export_choices(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    project.mkdir()
    opposing_faces_project(project)
    recipe_path = tmp_path / "gap-recipe.json"
    store_payload(recipe_path, RECIPE, {
        "faces": {"left": {"face_id": "left"}, "right": {"face_id": "right"}},
        "construct": [{"id": "hit", "op": "intersect_normal_plane",
                       "source_plane": "left", "destination_plane": "right", "through": [0, 0, 0]}],
        "measures": [{"id": "gap", "op": "distance_point_plane", "point": "hit", "plane": "left"}],
        "export": ["gap"],
    })
    rank_one = np.array([1., 3., 0., 0., 0., 0.])
    connection = np.outer(rank_one, rank_one)
    independent = (
        IndependentFaceErrors(np.eye(3), np.diag([0., 0.0025, 0.]), np.zeros((3, 3))),
        IndependentFaceErrors(np.eye(3), np.zeros((3, 3)), np.zeros((3, 3))),
    )
    source_errors = AssemblyErrors(SharedErrorResponse(np.eye(6), connection),
                                   SharedErrorResponse(np.zeros((6, 0)), np.zeros((0, 0))), independent, None)
    monkeypatch.setattr(survey_assembly, "assembly_covariance_parts", lambda *_: source_errors)
    gradient = np.array([np.nextafter(-3.0, -np.inf), 1.0, 0., 0., 0., 0.])
    monkeypatch.setattr(survey_assembly, "measurement_derivative",
                        lambda measurement, get, value: Differential(np.asarray(value), gradient))
    command = ["measure", "build", str(project), "--recipe", str(recipe_path)]

    assert load_active_survey(project) is None
    assert main(command) == 0
    first = load_active_survey(project)
    first_gap, = first.body["assembly"]["measurements"]
    assert first_gap["uncertainty"]["connection"]["covariance"] == [[2.0 ** -102]]
    assert first_gap["uncertainty"]["combined"]["covariance"] == [[0.0025]]
    preferences = export_preferences_path(project)
    choices = preferences.read_bytes()

    assert main(command) == 0
    second = load_active_survey(project)
    assert second.body["assembly"]["measurements"] == [first_gap]
    assert preferences.read_bytes() == choices
    saved = result_path(project, second.solution.identity)
    saved_bytes = saved.read_bytes()
    display, = (row for row in displayed_assembly_rows(second) if row.measurement)
    assert display.uncertainty["combined"] == (50.0,)
    destination = tmp_path / "gap-export.json"
    export_measure(project, destination)
    for path in (destination, destination.with_name("gap-export_summary.json")):
        exported, = json.loads(path.read_bytes())["body"]["measures"]
        assert exported["uncertainty"]["combined"] == [50.0]
        assert exported["requirement"]["status"] == "meets"

    connection[0, 0] = -0.09
    assert main(command) == 1
    assert "expected nonnegative variances" in capsys.readouterr().err
    assert saved.read_bytes() == saved_bytes
    assert preferences.read_bytes() == choices

    connection[0, 0] = 1.0
    connection[1, 0] = 2.5
    assert main(command) == 1
    assert "expected a symmetric covariance" in capsys.readouterr().err
    assert saved.read_bytes() == saved_bytes
    assert preferences.read_bytes() == choices


@pytest.mark.parametrize("conditional", [(3., 1323., 63.), (3., 12288., 192.)])
def test_constructed_plane_propagates_from_conditional_pose(tmp_path, conditional):
    _mixed_photo_face(tmp_path, scale=1., origin_x=0., conditional_case=conditional)
    measured = measure_survey(tmp_path)
    (_, compared), = compare_survey(measured, "front")

    run_survey(tmp_path)
    record = load_active_survey(tmp_path)
    _, photo = review_sources(record, "front")

    assert record.is_current
    assert photo.comparison.points == compared[1].points
    uncertainty = record.body["assembly"]["planes"]["front"]["uncertainty"]
    parts = [np.asarray(row["covariance"]) for name, row in uncertainty.items() if name != "combined"]
    assert uncertainty["connection"]["covariance"][3][3] > 0.
    assert uncertainty["photogrammetry"]["covariance"][3][3] > 0.
    np.testing.assert_allclose(uncertainty["combined"]["covariance"], sum(parts), rtol=1e-15)


def test_assembly_checks_only_photo_columns_used_by_its_faces(tmp_path):
    _mixed_photo_face(tmp_path, scale=1., origin_x=38.4, cross_factor=0.)
    points = load_photogrammetry(tmp_path)
    points.points.extend([PhotoPoint("unused_a", (215., 33., .25)), PhotoPoint("unused_b", (239., 91., -.5))])
    save_photogrammetry(tmp_path, points)
    path = covariance_path(tmp_path)
    with np.load(path, allow_pickle=False) as previous:
        inputs = dict(previous)
    names = [*inputs["photo_names"], "unused_a", "unused_b"]
    covariance = np.eye(15)
    # The adjustment reader allows normalization roundoff at this boundary.
    # The two unassigned coordinates do not affect the constructed front face.
    covariance[9, 12] = covariance[12, 9] = 1. + 6 * np.finfo(float).eps
    inputs.update(photo_names=names, photo_covariance=covariance,
                  photo_cross=np.pad(inputs["photo_cross"], ((0, 0), (0, 6))))
    np.savez(path, **inputs)
    registration_path = transforms_path(tmp_path)
    registration = load_payload(registration_path, TRANSFORMS)
    registration[FITTED_PHOTO_INPUT_VERSION] = fitted_photo_input_version(points, names)
    store_payload(registration_path, TRANSFORMS, registration, root=tmp_path)

    run_survey(tmp_path)

    assert load_active_survey(tmp_path).is_current


@pytest.mark.parametrize("location", ["measurement", "face", "source"])
def test_json_integer_overflow_is_refused(dimensions, capsys, location):
    project, saved, _ = dimensions
    save_survey_export(project, load_active_survey(project), ("raised",))
    document = json.loads(saved.read_text())
    body = document["body"]
    face = body["faces"]["left"]
    if location == "measurement":
        covariance = body["assembly"]["measurements"][0]["uncertainty"]["combined"]["covariance"]
    elif location == "face":
        covariance = face["covariance"]["combined"]
    else:
        covariance = face["sources"][0]["covariance"]["combined"]
    covariance[0][0] = 10 ** 309
    write_record(saved, MEASURE_RESULTS, body, root=project, inputs=document["inputs"])

    _check_cli_refusal(dimensions, capsys, "expected finite values")


@pytest.mark.parametrize(("operation", "invalid_unit", "expected_unit"), [
    ("distance_point_plane", "deg", "mm"),
    ("angle_planes", "mm", "deg"),
])
def test_wrong_unit_without_uncertainty(dimensions, capsys, operation, invalid_unit, expected_unit):
    project, saved, _ = dimensions
    save_survey_export(project, load_active_survey(project), ("raised",))
    document = json.loads(saved.read_text())
    measured, = document["body"]["assembly"]["measurements"]
    measured.pop("uncertainty")
    measured.update(op=operation, unit=invalid_unit)
    write_record(saved, MEASURE_RESULTS, document["body"], root=project, inputs=document["inputs"])

    _check_cli_refusal(dimensions, capsys, f"expected {expected_unit!r} for {operation}")


def test_unit_survives_missing_uncertainty(dimensions):
    project, saved, destination = dimensions
    document = json.loads(saved.read_text())
    measurements = document["body"]["assembly"]["measurements"]
    distance, = measurements
    distance.pop("uncertainty")
    measurements.append({"id": "test_angle", "op": "angle_planes", "plane_a": "raised", "plane_b": "face:right",
                         "value": 30, "unit": "deg"})
    write_record(saved, MEASURE_RESULTS, document["body"], root=project, inputs=document["inputs"])

    record = load_active_survey(project)
    rows = [row for row in displayed_assembly_rows(record) if row.measurement]
    assert [(row.kind, row.unit, row.uncertainty) for row in rows] == [("distance", "mm", {}), ("angle", "°", {})]
    export_measure(project, destination, chosen=(distance["id"], "test_angle"))
    for path in (destination, destination.with_name("dimensions_summary.json")):
        length, angle = json.loads(path.read_text())["body"]["measures"]
        assert (length["unit"], length["requirement"]["status"]) == ("mm", "unavailable")
        assert (angle["unit"], angle["requirement"]["status"]) == ("deg", "not_applicable")
        assert angle["value"] == 30
        assert not length["uncertainty"] and not angle["uncertainty"]


def test_missing_scan_invalidates_all_rows(dimensions):
    project, saved, destination = dimensions
    original = saved.read_bytes()
    (project / "sample.ply").rename(project / "moved.ply")

    record = load_active_survey(project)
    assert not record.is_current
    assert not displayed_assembly_rows(record)
    assert not measure_requirements(record, ())
    with pytest.raises(CalculationRefused):
        export_measure(project, destination)
    assert not destination.exists()
    assert saved.read_bytes() == original


def test_centre_reports_each_axis(dimensions):
    project, saved, destination = dimensions
    document = json.loads(saved.read_text())
    assembly = document["body"]["assembly"]
    shortcut = assembly["recipe"]["centre_sizes"]["housing"]
    first = shortcut["axes"][0]
    point = assembly["points"][first["center"]]
    point["uncertainty"] = _fit_uncertainty(np.diag([0.0001, 0.0004, 0.0009]))
    identities = []
    for axis in shortcut["axes"]:
        letter = axis["axis"]
        identity = f"centre:housing:{letter}:centre"
        identities.append(identity)
        axis.update(center=identity, faces=first["faces"], operations=[identity])
        axis["from"] = first["from"]
        assembly["points"][identity] = point
    write_record(saved, MEASURE_RESULTS, document["body"], root=project, inputs=document["inputs"])

    record = load_active_survey(project)
    rows = {row.identity: row for row in displayed_assembly_rows(record)}
    assert [rows[identity].uncertainty["combined"][0] for identity in identities] == pytest.approx([10, 20, 30])
    assert not measure_requirements(record, [rows[identity] for identity in identities])
    export_measure(project, destination, chosen=(identities[0],))
    for path in (destination, destination.with_name("dimensions_summary.json")):
        point, = json.loads(path.read_text())["body"]["points"].values()
        assert point["uncertainty"]["combined"] == pytest.approx([10, 20, 30])
        assert point["uncertainty_units"] == ["µm", "µm", "µm"]


def test_mixed_units_survive_export(dimensions):
    project, saved, destination = dimensions
    document = json.loads(saved.read_text())
    assembly = document["body"]["assembly"]
    covariance = np.diag([0.0001, 0.0004, 0.0009, 0.0, 4e-12, 4e-12])
    covariance[4, 5] = covariance[5, 4] = 3e-12
    assembly["lines"]["test_line"] = {
        "point": [1, 2, 3], "direction": [1, 0, 0],
        "uncertainty": _fit_uncertainty(covariance),
    }
    assembly["measurements"].append({
        "id": "test_angle", "op": "angle_line_plane", "line": "test_line", "plane": "raised",
        "value": 30, "unit": "deg", "uncertainty": _fit_uncertainty([[0.04]]),
    })
    write_record(saved, MEASURE_RESULTS, document["body"], root=project, inputs=document["inputs"])

    export_measure(project, destination, chosen=("raised", "test_line", "test_angle"))
    for path in (destination, destination.with_name("dimensions_summary.json")):
        body = json.loads(path.read_text())["body"]
        line = body["lines"]["test_line"]
        angle, = body["measures"]
        assert line["uncertainty"]["combined"] == pytest.approx([10, 20, 30, sqrt(7)])
        assert line["uncertainty_units"] == ["µm", "µm", "µm", "µrad"]
        assert angle["uncertainty"]["combined"] == pytest.approx([0.2 * np.pi / 180 * 1e6])
        assert angle["uncertainty_units"] == ["µrad"]
        assert angle["requirement"] == {"status": "not_applicable"}
        plane = body["planes"]["raised"]
        variance = assembly["planes"]["raised"]["uncertainty"]["combined"]["covariance"][3][3]
        assert plane["uncertainty"]["combined"][0] == pytest.approx(sqrt(variance) * 1000)

"""Construction keeps established geometry and carries analytic uncertainty."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.cli import main
from cloudet.data.formats import RECIPE, store_payload
from cloudet.data.object_faces import Face, Source
from cloudet.data.objects import Objects
from cloudet.data.object_storage import save_objects
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.core.plyio import write_ply_xyz
from cloudet.core.block_plane_fit import FaceChart
from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.measure.face_covariance import (
    FaceSourceEstimate, SharedFaceErrors, combine_face, project_shared_errors, shared_face_errors,
)
from cloudet.measure.build_geometry import built_shapes, construction_preview
from cloudet.measure.construction_geometry import ConstructionGeometry
from cloudet.measure import survey_assembly
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.recipe_checks import check_recipe
from cloudet.data.survey.result_format import read_saved_measurement
from cloudet.measure.measure_records import load_active_survey, read_recorded_survey, save_measure_results, survey_record_values
from cloudet.measure.source_comparison import compare_survey
from cloudet.measure.survey_assembly import build_survey
from cloudet.measure.survey_reads import SurveyReadSet
from cloudet.measure.survey_solution import SurveySolution
from cloudet.measure.survey_workflow import run_survey
from tests.support.survey_testbed import picked_project


def _measured(normals, shared_covariance=None, *, independent=False):
    covariance = np.zeros((0, 0)) if shared_covariance is None else shared_covariance
    shared = SharedFaceErrors(covariance, np.zeros((0, 0)), np.zeros((len(covariance), 0)), {}, {})
    fit = np.diag([0.01, 1e-6, 2e-6])
    faces = []
    for index, (name, normal, center) in enumerate(normals):
        normal = np.asarray(normal, dtype=float)
        chart = FaceChart.at(np.asarray(center, dtype=float), normal / np.linalg.norm(normal))
        derivative = np.zeros((3, shared.size))
        if shared.size:
            derivative[0, index if independent else 0] = 1
        source = FaceSourceEstimate(name, "scan", np.array([0.02, 0.001, -0.003]), derivative, fit, np.zeros((3, 3)))
        faces.append(combine_face(Face(name, name), chart, [source], (), shared))
    return SimpleNamespace(faces=tuple(faces), frame="photogrammetry", shared=shared, owners={})


@pytest.fixture(params=["connection", "photogrammetry"])
def near_cancelling_face(request):
    correlated = np.array([[1.0, 3.0], [3.0, 9.0]])
    parts = {name: correlated if name == request.param else np.zeros_like(correlated)
             for name in ("connection", "photogrammetry")}
    shared = SharedFaceErrors(parts["connection"], parts["photogrammetry"], np.zeros((2, 2)), {}, {})
    chart = FaceChart.at(np.zeros(3), np.array([0., 0., 1.]))
    gradient = [-3.0 - 2.0 ** -51, 1.0]
    derivative = np.array([gradient * 2, [0.] * 4, [0.] * 4])
    source = FaceSourceEstimate("Scan", "scan", np.zeros(3), derivative, np.eye(3), np.zeros((3, 3)))
    face = combine_face(Face("front", "Front"), chart, [source], (), shared)
    measured = SimpleNamespace(solution_id="synthetic", faces=(face,), frame="photogrammetry", shared=shared,
                               owners={"front": None}, warnings=(), point_samples=(), photo_frame_version=None)
    return measured, request.param


def test_shared_face_variance_reaches_build(near_cancelling_face):
    measured, component = near_cancelling_face
    recipe = {"faces": {"front": {"face_id": "front"}},
              "construct": [{"op": "offset", "id": "raised", "plane": "front", "distance_mm": 10.0}]}

    assembly = build_survey(measured, recipe)

    assert assembly.planes["raised"]["uncertainty"][component]["covariance"][3][3] == 2.0 ** -102


def test_source_variance_survives_save(tmp_path, near_cancelling_face):
    measured, component = near_cancelling_face
    empty_assembly = build_survey(measured, {"faces": {"other": {"face_id": "other"}}})
    comparisons = compare_survey(measured)
    body = survey_record_values(measured, comparisons, empty_assembly)
    solution = SurveySolution(measured.solution_id, None)

    save_measure_results(tmp_path, solution, body, SurveyReadSet(tmp_path, {}), sources={})

    record = read_saved_measurement(tmp_path, solution.identity)
    source = record["body"]["faces"]["front"]["sources"][0]
    assert source["covariance"][component][0][0] == 2.0 ** -102


@pytest.mark.parametrize("components", [
    ("connection",),
    ("photogrammetry",),
    ("connection", "photogrammetry"),
])
def test_face_fit_keeps_near_shared_errors(components):
    rank_one = 2.0 ** 60 * np.array([[1., 3.], [3., 9.]])
    contributions = {name: rank_one if name in components else np.zeros_like(rank_one)
                     for name in ("connection", "photogrammetry")}
    shared = SharedFaceErrors(contributions["connection"], contributions["photogrammetry"], np.zeros((2, 2)), {}, {})
    chart = FaceChart.at(np.zeros(3), np.array([0., 0., 1.]))
    gradient = [-3.0 - 2.0 ** -51, 1.0]
    derivative = np.array([gradient * 2, [0.] * 4, [0.] * 4])
    source = FaceSourceEstimate("Scan", "scan", np.zeros(3), derivative, np.eye(3), np.zeros((3, 3)))

    face = combine_face(Face("front", "Front"), chart, [source], (), shared)

    assert face.warnings == ()
    np.testing.assert_array_equal(face.value, source.value)
    expected = 1.0 + len(components) * 2.0 ** -42
    assert face.source_joint_covariance[0, 0] == expected
    assert face.covariance["combined"][0, 0] == pytest.approx(expected, rel=1e-15)
    for name in components:
        assert face.covariance[name][0, 0] == pytest.approx(2.0 ** -42, rel=1e-15, abs=0.0)


def test_photo_response_keeps_original_coordinates_and_correlations():
    photo = np.array([[4., 1., 0.], [1., 2., 0.], [0., 0., 1.]])
    response = np.zeros((6, 3))
    response[0, :2] = [1., 2.]
    cross = response @ photo
    conditional = 2 * np.eye(6)
    pose = PoseCovariance(conditional + cross @ response.T, np.zeros(3), {"scan": 0}, {})
    shared = shared_face_errors(pose, photo, cross, {"point": 0})
    derivative = np.zeros((2, shared.size))
    # The second photo coordinate has no direct derivative for either row.
    derivative[0, [0, 6]] = [1., -1.]
    derivative[1, 0] = 1.

    connection, photogrammetry = project_shared_errors(derivative, shared, "face")
    diagonal = project_shared_errors(derivative, shared, "points", per_row=True)

    np.testing.assert_allclose(connection, [[2., 2.], [2., 2.]])
    np.testing.assert_allclose(photogrammetry, [[8., 10.], [10., 16.]])
    np.testing.assert_allclose(diagonal, [[2., 2.], [8., 16.]])


def test_photo_response_keeps_small_effect_after_direct_cancellation():
    large = 2.0 ** 27
    shared = SharedFaceErrors(np.eye(1), np.eye(1), np.array([[large - 1.]]), {}, {})
    derivative = np.array([[large + 1., -large ** 2]])
    _, photo = project_shared_errors(derivative, shared, "face")
    _, diagonal = project_shared_errors(derivative, shared, "points", per_row=True)

    np.testing.assert_array_equal(photo, [[1.]])
    np.testing.assert_array_equal(diagonal, [1.])


def _step(op, name, **kwargs):
    return {"op": op, "id": name, **kwargs}


def _recipe():
    return {
        "faces": {key: {"face_id": key} for key in ("a", "b", "c")},
        "construct": [
            _step("offset", "raised", plane="a", distance_mm=25.0),
            _step("intersect_three_planes", "corner", plane_a="a", plane_b="b", plane_c="c"),
            _step("intersect_planes", "edge", plane_a="a", plane_b="b"),
            _step("intersect_line_plane", "edge_end", line="edge", plane="c"),
            _step("intersect_normal_plane", "hit", source_plane="a", destination_plane="raised"),
            _step("line_from_point_normal", "axis_a", point="corner", plane="a"),
            _step("line_from_point_normal", "axis_b", point="corner", plane="b"),
            _step("line_from_two_points", "edge_hit", point_a="corner", point_b="hit"),
            _step("midpoint_line_planes", "mid", line="axis_a", plane_a="a", plane_b="raised"),
            _step("plane_from_plane_point", "plane_parallel", plane="b", point="hit"),
            _step("plane_from_line_point", "plane_normal", line="axis_b", point="mid"),
            _step("plane_from_two_lines", "plane_two_lines", line_a="axis_a", line_b="axis_b"),
            _step("rotate_plane_about_line", "rotated_plane", plane="a", line="axis_b", angle_deg=24.0),
            _step("rotate_point_about_line", "rotated_point", point="hit", line="axis_b", angle_deg=31.0),
            _step("rotate_line_about_line", "rotated_line", line="axis_a", axis="axis_b", angle_deg=17.0),
        ],
        "frame": {"axis": "axis_b", "origin": "corner", "yaw_line": "axis_a", "yaw_to": "x"},
        "measures": [
            _step("distance_points", "distance", point_a="hit", point_b="rotated_point"),
            _step("distance_point_plane", "point_plane", point="rotated_point", plane="c"),
            _step("distance_point_line", "point_line", point="rotated_point", line="edge_hit"),
            _step("angle_planes", "angle_pp", plane_a="rotated_plane", plane_b="c"),
            _step("angle_lines", "angle_ll", line_a="axis_a", line_b="axis_b"),
            _step("angle_line_plane", "angle_lp", line="axis_a", plane="c"),
            _step("distance_point_plane", "aligned_distance", point="rotated_point", plane="aligned.yz"),
        ],
    }


def _assembly_input():
    return _measured([
        ("a", [1., .1, .04], [110., 50., 70.]),
        ("b", [.05, 1., .14], [50., 55., 30.]),
        ("c", [.08, .11, 1.], [90., 70., 87.]),
    ])


def _with_face_offsets(result, offsets):
    faces = tuple(
        replace(face, value=face.value + delta)
        for face, delta in zip(result.faces, offsets.reshape(-1, 3))
    )
    return SimpleNamespace(**{**vars(result), "faces": faces})


def _record_values(record):
    keys = ("normal", "d", "point", "direction", "xyz")
    return np.concatenate([np.atleast_1d(record[name]) for name in keys if name in record])


def _values(assembled):
    return {**{name: np.array([entry["value"]]) for entry in assembled.measurements for name in (entry["id"],)},
            **{name: _record_values(row) for group in (assembled.planes, assembled.lines, assembled.points)
               for name, row in group.items()}}


def _uncertainties(assembled):
    return {name: np.asarray(row["uncertainty"]["combined"]["covariance"])
            for name, row in [(entry["id"], entry) for entry in assembled.measurements] +
            list(assembled.planes.items()) + list(assembled.lines.items()) + list(assembled.points.items())}


def _anchored_faces(specifications):
    shared = SharedFaceErrors(np.array([[4.]]), np.zeros((0, 0)), np.zeros((1, 0)), {}, {})
    faces = []
    for name, center, normal, tilt, shared_height in specifications:
        chart = FaceChart.at(np.array(center, dtype=float), np.array(normal, dtype=float))
        value = np.r_[0., chart.axes.T @ np.asarray(tilt, dtype=float)]
        response = np.array([[shared_height], [0.], [0.]])
        source = FaceSourceEstimate("Scan", "scan", value, response, np.diag([.01, 1e-6, 2e-6]), np.zeros((3, 3)))
        faces.append(combine_face(Face(name, name), chart, [source], (), shared))
    return SimpleNamespace(solution_id="synthetic", faces=tuple(faces), frame="photogrammetry", shared=shared,
                           owners={face.face_id: None for face in faces}, warnings=(), point_samples=(),
                           photo_frame_version=None)


def _save_anchored_survey(project, measured, assembly):
    solution = SurveySolution(measured.solution_id, None)
    body = survey_record_values(measured, compare_survey(measured), assembly)
    save_measure_results(project, solution, body, SurveyReadSet(project, {}), sources={})
    return read_recorded_survey(project, solution.identity)


def test_equal_explicit_and_inherited_coordinates_have_different_uncertainty(tmp_path):
    measured = _anchored_faces([
        ("source", [10., 20., 30.], [0., 0., 1.], [-.25, 0., 0.], 1.),
        ("roof", [10., 20., 40.], [0., 0., 1.], [0., 0., 0.], 0.),
    ])
    recipe = {
        "faces": {name: {"face_id": name} for name in ("source", "roof")},
        "construct": [
            _step("intersect_normal_plane", "inherited", source_plane="source", destination_plane="roof"),
            _step("intersect_normal_plane", "fixed", source_plane="source", destination_plane="roof",
                  through=[10., 20., 30.]),
            _step("plane_from_plane_point", "through_hit", plane="roof", point="fixed"),
        ],
    }
    assembly = build_survey(measured, recipe)
    recorded = _save_anchored_survey(tmp_path, measured, assembly)
    points = recorded.body["assembly"]["points"]
    assert assembly.warnings == ()
    assert set(points) == {"inherited", "fixed"}
    assert set(recorded.body["assembly"]["planes"]) == {"source", "roof", "through_hit"}
    for name, expected_variance in (("inherited", .25), ("fixed", 0.)):
        np.testing.assert_allclose(points[name]["xyz"], [12.5, 20., 40.], rtol=0, atol=1e-12)
        preview = construction_preview(recorded, recipe, name)
        assert preview.kind == "point"
        np.testing.assert_allclose(preview.anchor, points[name]["xyz"], rtol=0, atol=1e-12)
        assert points[name]["uncertainty"]["connection"]["covariance"][0][0] == pytest.approx(expected_variance)
    shape = construction_preview(recorded, recipe, "through_hit")
    assert shape.kind == "plane"
    np.testing.assert_allclose(shape.anchor, points["fixed"]["xyz"], rtol=0, atol=1e-12)

    step = 1e-4
    delta = np.array([step, 0., 0., 0., 0., 0.])
    hi = _values(build_survey(_with_face_offsets(measured, delta), recipe))
    lo = _values(build_survey(_with_face_offsets(measured, -delta), recipe))
    assert (hi["inherited"][0] - lo["inherited"][0]) / (2 * step) == pytest.approx(-.25)
    assert (hi["fixed"][0] - lo["fixed"][0]) / (2 * step) == pytest.approx(0.)


def test_skew_line_uncertainty_does_not_discard_nominal_constructions(tmp_path):
    measured = _anchored_faces([
        ("a", [10., 20., 0.], [0., 0., 1.], [0., 0., 0.], 0.),
        ("d", [13., 28., 0.], [0., 0., 1.], [0., 0., 0.], 0.),
        ("b", [0., 0., 5.], [0., 1., 0.], [0., 0., 0.], 0.),
        ("c", [0., 0., 6.], [1., 0., 0.], [0., 0., 0.], 0.),
        ("roof", [10., 20., 40.], [0., 0., 1.], [0., 0., 0.], 0.),
    ])
    recipe = {
        "faces": {name: {"face_id": name} for name in ("a", "d", "b", "c", "roof")},
        "construct": [_step("intersect_planes", "ab", plane_a="a", plane_b="b")],
        "measures": [],
    }
    expected = {"ab": "line"}
    for side, other in (("skew", "d"), ("coplanar", "a")):
        line, plane, offset, point, size = (f"{side}_{kind}" for kind in ("line", "plane", "offset", "hit", "size"))
        expected.update({line: "line", plane: "plane", offset: "plane", point: "point", size: "distance"})
        recipe["construct"].extend([
            _step("intersect_planes", line, plane_a=other, plane_b="c"),
            _step("plane_from_two_lines", plane, line_a="ab", line_b=line),
            _step("offset", offset, plane=plane, distance_mm=5.),
            _step("intersect_normal_plane", point, source_plane=offset, destination_plane="roof"),
        ])
        recipe["measures"].append(_step("distance_point_plane", size, point=point, plane="a"))

    assembly = build_survey(measured, recipe)
    recorded = _save_anchored_survey(tmp_path, measured, assembly)
    rows = recorded.body["assembly"]
    shapes = built_shapes(recorded, recipe, expected)
    assert {name: shape.kind for name, shape in shapes.items()} == expected
    for side in ("skew", "coplanar"):
        point = f"{side}_hit"
        assert point in rows["points"]
        np.testing.assert_allclose(rows["points"][point]["xyz"], [10., 20., 40.], rtol=0, atol=1e-12)
        np.testing.assert_allclose(shapes[point].anchor, rows["points"][point]["xyz"], rtol=0, atol=1e-12)
        for kind, suffix in (("planes", "plane"), ("planes", "offset"), ("points", "hit")):
            assert ("uncertainty" in rows[kind][f"{side}_{suffix}"]) == (side == "coplanar")
    sizes = {row["id"]: row for row in rows["measurements"]}
    assert sizes.keys() == {"skew_size", "coplanar_size"}
    assert sizes["skew_size"]["value"] == sizes["coplanar_size"]["value"] == 40.
    assert "uncertainty" not in sizes["skew_size"]
    assert sizes["coplanar_size"]["uncertainty"]["combined"]["covariance"][0][0] > 0.
    assert rows["warnings"] == [
        "skew_plane: uncertainty unavailable (line errors can make the two lines skew)",
        "skew_offset: uncertainty unavailable ('skew_plane')",
        "skew_hit: uncertainty unavailable ('skew_offset')",
        "skew_size: uncertainty unavailable ('skew_hit')",
    ]


def test_external_recipe_rejects_unused_operands_before_saving(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    picked_project(root)
    construct = [
        _step("offset", "raised", plane="front", distance_mm=8.),
        _step("intersect_normal_plane", "hit", source_plane="front", destination_plane="raised",
              through=[7., 9., 0.]),
        _step("line_from_point_normal", "axis", plane="front", point="hit"),
        _step("plane_from_plane_point", "at_hit", plane="front", point="hit", label="At the hit"),
        _step("offset", "second_offset", plane="at_hit", distance_mm=3.),
    ]
    recipe = {
        "faces": {"front": {"face_id": "front"}},
        "construct": construct,
        "frame": {"axis": "axis", "origin": "hit"},
        "measures": [_step("distance_point_plane", "height", point="hit", plane="front", label="Height")],
    }
    valid_path = store_payload(tmp_path / "selected.json", RECIPE, recipe)
    valid = run_survey(root, recipe_path=valid_path)
    previous = valid.saved.read_bytes()
    recorded = load_active_survey(root)
    assert recorded.is_current
    assembly = recorded.body["assembly"]
    assert set(assembly["planes"]) == {"front", "raised", "at_hit", "second_offset"}
    assert set(assembly["points"]) == {"hit"} and set(assembly["lines"]) == {"axis"}
    assert assembly["frame"] is not None
    assert assembly["points"]["hit"]["through"] == [7., 9., 0.]
    assert assembly["recipe"]["construct"][3]["label"] == "At the hit"
    measurement, = assembly["measurements"]
    assert measurement["id"] == "height" and measurement["label"] == "Height"
    assert measurement["value"] == pytest.approx(8.)

    for name, field, operand in (("missing-point", "point", "missing"), ("known-point", "point", "hit"),
                                 ("extra-plane", "plane_a", "front")):
        invalid_step = {**construct[-1], field: operand}
        invalid = {**recipe, "construct": [*construct[:-1], invalid_step]}
        invalid_path = store_payload(tmp_path / f"{name}.json", RECIPE, invalid)
        with pytest.raises(InvalidMeasurement, match=f"offset does not accept operand fields '{field}'"):
            run_survey(root, recipe_path=invalid_path)
        assert valid.saved.read_bytes() == previous
        assert load_active_survey(root).is_current


def test_values_follow_existing_recipe():
    """Assembly values follow the existing recipe."""
    measured, recipe = _assembly_input(), _recipe()
    actual = build_survey(measured, recipe)
    fixture = Path(__file__).with_name("fixtures") / "survey_construction.json"
    expected = json.loads(fixture.read_text())
    observed = _values(actual)
    assert not actual.warnings
    assert observed.keys() == expected.keys()
    for name in expected:
        np.testing.assert_allclose(observed[name], expected[name], atol=1e-9, rtol=0, err_msg=name)


def test_covariance_matches_differences():
    """Assembly covariance matches central differences."""
    measured, recipe = _assembly_input(), _recipe()
    actual = _uncertainties(build_survey(measured, recipe))
    step = 1e-6
    differences = []
    for delta in np.eye(9) * step:
        hi = _values(build_survey(_with_face_offsets(measured, delta), recipe))
        lo = _values(build_survey(_with_face_offsets(measured, -delta), recipe))
        differences.append({name: (hi[name] - lo[name]) / (2 * step) for name in actual})
    covariance = np.kron(np.eye(3), np.diag([0.01, 1e-6, 2e-6]))
    for name, propagated in actual.items():
        gradient = np.column_stack([column[name] for column in differences])
        reference = gradient @ covariance @ gradient.T
        np.testing.assert_allclose(propagated, reference, rtol=1e-6, atol=1e-9, err_msg=name)


@pytest.mark.parametrize(("independent", "pose_covariance", "distance_variance"), [
    (False, [[4.0]], 0.0),
    (True, [[4.0, 0.0], [0.0, 4.0]], 8.0),
])
def test_only_shared_translation_cancels(independent, pose_covariance, distance_variance):
    measured = _measured([
        ("left", [1., 0., 0.], [5., 0., 0.]),
        ("right", [1., 0., 0.], [25., 0., 0.]),
    ], shared_covariance=np.array(pose_covariance), independent=independent)
    recipe = {
        "faces": {name: {"face_id": name} for name in ("left", "right")},
        "construct": [_step("intersect_normal_plane", "hit", source_plane="left", destination_plane="right",
                            through=[0., 0., 0.])],
        "measures": [_step("distance_point_plane", "gap", point="hit", plane="left")],
    }
    assembled = build_survey(measured, recipe)
    measured_distance, = assembled.measurements
    position = assembled.points["hit"]["uncertainty"]["connection"]["covariance"][0][0]
    distance = measured_distance["uncertainty"]["connection"]["covariance"][0][0]
    assert position == pytest.approx(4.0, rel=1e-4)
    assert distance == pytest.approx(distance_variance, rel=1e-4, abs=1e-20)


def test_assembly_keeps_independent_photo_noise_after_shared_translation_cancels():
    shared = SharedFaceErrors(np.zeros((0, 0)), np.array([[4.]]), np.zeros((0, 1)), {}, {})
    derivative = np.array([[1.], [0.], [0.]])
    faces = []
    for name, position in (("left", 5.), ("right", 25.)):
        chart = FaceChart.at(np.array([position, 0., 0.]), np.array([1., 0., 0.]))
        source = FaceSourceEstimate("photo", None, np.zeros(3), derivative, np.zeros((3, 3)),
                                    np.diag([.0004, 0., 0.]))
        faces.append(combine_face(Face(name, name), chart, [source], (), shared))
    measured = SimpleNamespace(faces=tuple(faces), frame="photogrammetry", shared=shared, owners={})
    recipe = {
        "faces": {name: {"face_id": name} for name in ("left", "right")},
        "construct": [_step("intersect_normal_plane", "hit", source_plane="left", destination_plane="right",
                            through=[0., 0., 0.])],
        "measures": [_step("distance_point_plane", "gap", point="hit", plane="left")],
    }

    measurement, = build_survey(measured, recipe).measurements

    assert measurement["uncertainty"]["connection"]["covariance"] == [[0.]]
    assert measurement["uncertainty"]["photogrammetry"]["covariance"] == [[.0008]]
    assert measurement["uncertainty"]["combined"]["covariance"] == [[.0008]]


def _alias_gap(tilted, *, use_alias):
    measured = _measured([("wall", [1., 0., 0.], [5., 0., 0.])], shared_covariance=np.array([[4.]]))
    if not tilted:
        measured.faces = (replace(measured.faces[0], value=np.zeros(3)),)
    offset_face = "right" if use_alias else "left"
    recipe = {
        "faces": {name: {"face_id": "wall"} for name in (("left", "right") if use_alias else ("left",))},
        "construct": [_step("offset", "raised", plane=offset_face, distance_mm=25.),
                      _step("intersect_normal_plane", "hit", source_plane="left", destination_plane="raised")],
        "measures": [_step("distance_point_plane", "gap", point="hit", plane="left")],
    }
    measurement, = build_survey(measured, recipe).measurements
    return measurement


@pytest.mark.parametrize("tilted", [False, True])
def test_assembly_reuses_one_face_across_aliases(tilted):
    aliased = _alias_gap(tilted, use_alias=True)
    single = _alias_gap(tilted, use_alias=False)

    assert aliased == single
    assert aliased["value"] == pytest.approx(25.)
    if not tilted:
        assert aliased["uncertainty"]["combined"]["covariance"] == [[0.]]


@pytest.mark.xfail(strict=True, reason="The tilted plane's constant gap still has a rounded geometric derivative.")
def test_tilted_plane_offset_has_exactly_constant_distance():
    assert _alias_gap(tilted=True, use_alias=False)["uncertainty"]["combined"]["covariance"] == [[0.]]


def test_build_names_missing_opposite_faces(tmp_path, capsys):
    """Build reports missing opposite faces."""
    cloud = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    write_ply_xyz(tmp_path / "scan.ply", cloud)
    save_scans(tmp_path, ScanSet([Scan("scan", "scan.ply")]))
    objects = Objects()
    obj = objects.add_object("Box")
    objects.add_face(Face("side", "Side", direction="L", sources=[Source("pick", "scan", region=np.arange(3))]), obj.id)
    save_objects(tmp_path, objects)
    assert main(["measure", "build", str(tmp_path)]) == 0
    assert "Box: cannot compute center and sizes" in capsys.readouterr().out


def test_derivative_gets_numeric_operands():
    """Numeric recipe operands reach the derivative as numbers."""
    measured = _assembly_input()
    recipe = {
        "faces": {"a": {"face_id": "a"}},
        "construct": [_step("offset", "raised", plane="a", distance_mm="25.0")],
    }

    result = build_survey(measured, recipe)

    assert "uncertainty" in result.planes["raised"]



def test_unexpected_geometry_error_escapes(monkeypatch):
    """Unexpected geometry error is propagated."""
    def broken(*args, **kwargs):
        raise ValueError("calculation failed unexpectedly")

    monkeypatch.setattr(ConstructionGeometry, "construct", broken)

    with pytest.raises(ValueError, match="calculation failed unexpectedly"):
        build_survey(_assembly_input(), _recipe())



def test_unexpected_derivative_error_escapes(monkeypatch):
    """Unexpected measurement derivative error is propagated."""
    def broken(*args, **kwargs):
        raise ValueError("derivative failed unexpectedly")

    monkeypatch.setattr(survey_assembly, "measurement_derivative", broken)

    with pytest.raises(ValueError, match="derivative failed unexpectedly"):
        build_survey(_assembly_input(), _recipe())

def test_rejects_cross_group_id():
    recipe = _recipe()
    recipe["measures"][0]["id"] = recipe["construct"][0]["id"]
    with pytest.raises(InvalidMeasurement, match="duplicate id"):
        check_recipe(recipe)


@pytest.mark.parametrize("distance", ["NaN", "inf"])
def test_refuses_nonfinite_offset(distance):
    recipe = _recipe()
    recipe["construct"][0]["distance_mm"] = distance
    with pytest.raises(InvalidMeasurement, match="expected finite number"):
        check_recipe(recipe)

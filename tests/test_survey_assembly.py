"""Construction keeps established geometry and carries analytic uncertainty."""

from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.cli import main
from cloudet.data.objects import Face, Objects, Source, save_objects
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.core.plyio import write_ply_xyz
from cloudet.measure.face_block_fit import FaceChart
from cloudet.measure.face_covariance import FaceSourceEstimate, SharedFaceErrors, combine_face
from cloudet.measure.reduction_session import ReductionSession
from cloudet.measure import survey_assembly
from cloudet.measure.survey_assembly import build_survey


def _measured(normals, shared_covariance=None):
    covariance = np.zeros((0, 0)) if shared_covariance is None else shared_covariance
    shared = SharedFaceErrors(covariance, np.zeros_like(covariance), {}, {})
    fit = np.diag([0.01, 1e-6, 2e-6])
    faces = []
    for name, normal, center in normals:
        normal = np.asarray(normal, dtype=float)
        chart = FaceChart.at(np.asarray(center, dtype=float), normal / np.linalg.norm(normal))
        derivative = np.zeros((3, shared.size))
        if shared.size:
            derivative[0, 0] = 1
        source = FaceSourceEstimate(name, "scan", np.array([0.02, 0.001, -0.003]), derivative, fit, np.zeros((3, 3)))
        faces.append(combine_face(Face(name, name), chart, [source], (), shared))
    return SimpleNamespace(faces=tuple(faces), frame="photogrammetry", shared=shared, owners={})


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


def _legacy_assembly(result, recipe, offsets):
    faces = {face.face_id: (face, face.value + delta) for face, delta in zip(result.faces, offsets.reshape(-1, 3))}

    def bind(alias, spec):
        face, value = faces[spec["face_id"]]
        anchor = face.chart.origin + value[0] * face.chart.normal
        return face.chart.plane(value), {"group_name": alias}, anchor

    session = ReductionSession()
    session.apply_recipe(recipe, bind_face=bind)
    return session.to_result()


def _record_values(record):
    keys = ("normal", "d", "point", "direction", "xyz")
    return np.concatenate([np.atleast_1d(record[name]) for name in keys if name in record])


def _values(assembled):
    measures = assembled.measurements if hasattr(assembled, "measurements") else assembled.measures
    return {**{name: np.array([entry["value"]]) for entry in measures for name in (entry["id"],)},
            **{name: _record_values(row) for group in (assembled.planes, assembled.lines, assembled.points)
               for name, row in group.items()}}


def _uncertainties(assembled):
    return {name: np.asarray(row["uncertainty"]["combined"]["covariance"])
            for name, row in [(entry["id"], entry) for entry in assembled.measurements] +
            list(assembled.planes.items()) + list(assembled.lines.items()) + list(assembled.points.items())}


def test_assembly_values_follow_the_existing_recipe():
    measured, recipe = _assembly_input(), _recipe()
    actual = build_survey(measured, recipe)
    old = _values(_legacy_assembly(measured, recipe, np.zeros(9)))
    observed = _values(actual)
    assert not actual.warnings
    assert observed.keys() == old.keys()
    for name in old:
        np.testing.assert_allclose(observed[name], old[name], atol=1e-9, rtol=0, err_msg=name)


def test_assembly_covariance_matches_central_differences():
    measured, recipe = _assembly_input(), _recipe()
    actual = _uncertainties(build_survey(measured, recipe))
    step = 1e-6
    differences = []
    for delta in np.eye(9) * step:
        hi = _values(_legacy_assembly(measured, recipe, delta))
        lo = _values(_legacy_assembly(measured, recipe, -delta))
        differences.append({name: (hi[name] - lo[name]) / (2 * step) for name in actual})
    covariance = np.kron(np.eye(3), np.diag([0.01, 1e-6, 2e-6]))
    for name, propagated in actual.items():
        gradient = np.column_stack([column[name] for column in differences])
        reference = gradient @ covariance @ gradient.T
        np.testing.assert_allclose(propagated, reference, rtol=1e-6, atol=1e-9, err_msg=name)


def test_shared_translation_cancels_in_a_distance():
    measured = _measured([
        ("left", [1., 0., 0.], [5., 0., 0.]),
        ("right", [1., 0., 0.], [25., 0., 0.]),
    ], shared_covariance=np.array([[4.0]]))
    recipe = {
        "faces": {name: {"face_id": name} for name in ("left", "right")},
        "construct": [_step("intersect_normal_plane", "hit", source_plane="left", destination_plane="right",
                            through=[0., 0., 0.])],
        "measures": [_step("distance_point_plane", "gap", point="hit", plane="left")],
    }
    assembled = build_survey(measured, recipe)
    measured_distance, = assembled.measurements
    assert assembled.points["hit"]["uncertainty"]["connection"]["sigma"][0] > 1.9
    assert measured_distance["uncertainty"]["connection"]["sigma"][0] < 1e-10


def test_build_reports_missing_opposite_faces(tmp_path, capsys):
    cloud = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    write_ply_xyz(tmp_path / "scan.ply", cloud)
    save_scans(tmp_path, ScanSet([Scan("scan", "scan.ply")]))
    objects = Objects()
    obj = objects.add_object("Box")
    objects.add_face(Face("side", "Side", direction="L", sources=[Source("pick", "scan", region=np.arange(3))]), obj.id)
    save_objects(tmp_path, objects)
    assert main(["measure", "build", str(tmp_path)]) == 0
    assert "Box: cannot compute center and sizes" in capsys.readouterr().out


def test_numeric_recipe_operands_reach_the_derivative_as_numbers():
    measured = _assembly_input()
    recipe = {
        "faces": {"a": {"face_id": "a"}},
        "construct": [_step("offset", "raised", plane="a", distance_mm="25.0")],
    }

    result = build_survey(measured, recipe)

    assert "uncertainty" in result.planes["raised"]



def test_unexpected_geometry_error_is_propagated(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("calculation failed unexpectedly")

    monkeypatch.setattr(ReductionSession, "apply_construction", broken)

    with pytest.raises(ValueError, match="calculation failed unexpectedly"):
        build_survey(_assembly_input(), _recipe())



def test_unexpected_measurement_derivative_error_is_propagated(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("derivative failed unexpectedly")

    monkeypatch.setattr(survey_assembly, "measurement_derivative", broken)

    with pytest.raises(ValueError, match="derivative failed unexpectedly"):
        build_survey(_assembly_input(), _recipe())

"""Evaluate previews against the saved planes without writing a recipe."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.plane_geometry import inplane_basis
from cloudet.measure.construction_geometry import ConstructionGeometry
from cloudet.measure.geometry import project_point_to_line, project_point_to_plane
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.measurement_values import evaluate_measurement
from cloudet.data.survey.ops import MEASURE_OPS
from cloudet.data.survey.recipe_checks import check_recipe


@dataclass(frozen=True)
class BuildGeometry:
    """Nominal geometry required to draw one construction or dimension."""

    kind: str
    value: object
    anchor: np.ndarray
    amount: float | None = None
    unit: str = ""


def match_measurement(command, operands):
    """Infer the measurement and its recipe fields from the operand kinds."""
    for definition in MEASURE_OPS:
        if not definition.op.startswith(command + "_"):
            continue
        fields = definition.operands
        for ordered in (operands, operands[::-1]):
            if tuple(field.kind for field in fields) == tuple(choice.kind for choice in ordered):
                return definition.op, {field.key: choice for field, choice in zip(fields, ordered)}
    raise InvalidMeasurement(f"{command.capitalize()} is unavailable for those two kinds of geometry.")


def survey_geometry(record, recipe):
    """Rebuild the nominal recipe geometry using the recorded object-face fits."""
    recipe = deepcopy(recipe)
    checked = check_recipe(recipe)
    geometry = ConstructionGeometry(checked.frame)
    for identity, spec in recipe["faces"].items():
        face_id = spec["face_id"]
        face = record.face(face_id)
        if face is not None and face.plane is not None:
            data = record.body["faces"][face_id]
            anchor = data.get("anchor_xyz_mm", face.chart.origin)
            geometry.bind_face(identity, face_id, face.plane, anchor)
    for step in checked.constructions:
        try:
            geometry.construct(step)
        except CalculationRefused:
            # An unrelated missing operand does not invalidate another construction.
            continue
    return geometry, checked


def _construction_shape(geometry, identity):
    kind = geometry.kind_of(identity)
    value = geometry.value(identity)
    if kind == "plane":
        anchor = project_point_to_plane(geometry.anchors.get(identity, np.zeros(3)), value)
    elif kind == "line":
        anchor = project_point_to_line(geometry.anchors.get(identity, value.point), value)
    else:
        anchor = value
    return BuildGeometry(kind, value, anchor)


def _distance_shape(geometry, spec):
    if spec["op"] == "distance_points":
        return geometry.point(spec["point_a"]), geometry.point(spec["point_b"])
    start = geometry.point(spec["point"])
    if spec["op"] == "distance_point_plane":
        return start, project_point_to_plane(start, geometry.plane(spec["plane"]))
    return start, project_point_to_line(start, geometry.line(spec["line"]))


def _angle_shape(geometry, spec):
    if spec["op"] == "angle_lines":
        first = geometry.line(spec["line_a"])
        second = geometry.line(spec["line_b"])
        return (first.point + second.point) / 2, first.direction, second.direction
    if spec["op"] == "angle_planes":
        first, second = spec["plane_a"], spec["plane_b"]
        left, right = geometry.plane(first), geometry.plane(second)
        left_anchor = geometry.anchors.get(first, -left.d * left.normal)
        right_anchor = geometry.anchors.get(second, -right.d * right.normal)
        return (left_anchor + right_anchor) / 2, left.normal, right.normal
    line = geometry.line(spec["line"])
    normal = geometry.plane(spec["plane"]).normal
    along_plane = line.direction - (line.direction @ normal) * normal
    if np.linalg.norm(along_plane) <= np.finfo(float).eps:
        along_plane = inplane_basis(normal)[0]
    return line.point, along_plane / np.linalg.norm(along_plane), line.direction


def _measurement_shape(geometry, spec):
    measurement = evaluate_measurement(geometry, spec)
    if measurement["unit"] == "mm":
        start, end = _distance_shape(geometry, spec)
        return BuildGeometry("distance", (start, end), (start + end) / 2, measurement["value"], "mm")
    centre, first, second = _angle_shape(geometry, spec)
    return BuildGeometry("angle", (first, second), centre, measurement["value"], "°")


def construction_preview(record, recipe, identity):
    """Return the geometry of one proposed step without refitting or saving."""
    geometry, checked = survey_geometry(record, recipe)
    for spec in checked.measurements:
        if spec["id"] == identity:
            return _measurement_shape(geometry, spec)
    if identity not in geometry.entities:
        raise InvalidMeasurement("Cannot construct this geometry from the chosen operands.")
    return _construction_shape(geometry, identity)


def built_shapes(record, recipe, identities):
    """Reuse one evaluation for the objects and dimensions visible in the scene."""
    if not identities or not recipe.get("faces"):
        return {}
    geometry, checked = survey_geometry(record, recipe)
    measures = {spec["id"]: spec for spec in checked.measurements}
    found = {}
    for identity in identities:
        try:
            if identity in measures:
                found[identity] = _measurement_shape(geometry, measures[identity])
            elif identity in geometry.entities:
                found[identity] = _construction_shape(geometry, identity)
        except CalculationRefused:
            continue
    return found
